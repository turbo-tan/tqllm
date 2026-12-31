// X3 routed-expert matvec (moe_window.cuh) on a bank that mixes K2 and K3 experts (an EXL3 pack does): every
// (token, slot) output must match a host GEMV of that expert's dequant_rows weights, and a token's output must be
// bit-identical whether it runs alone (n = 1) or in a batch (n = 6, the verify chunk), for both input modes.
// Two column widths: 1024 (64 k slices, one k part per part) and 3072 (192 slices, so the routed path splits k into
// parts and the partial sums of every column go through P in another order).
#include "weight_format.hpp"
#include "cpu_x3.hpp"
#include "device_caps.hpp"
#include "graph_capture.hpp"
#include "moe_kernels.cuh"
#include "x3_record.hpp"
#include "window.hpp"
#include "gguf.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <signal.h>
#include <sys/prctl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char ** environ;

using namespace tqllm;

namespace {
uint32_t g = 777u;
uint32_t lcg() { g = g * 1664525u + 1013904223u; return g; }
float rnd() { return (float(int32_t(lcg() >> 8)) / float(1 << 23)) * 0.5f; }
bool ok = true;
// The checks run while a second process keeps the GPU busy (--gpu-load below): the GPU then time-slices between the two
// contexts and the order in which this process's streams run is no longer the launch order. That is how ctest -j or any
// other GPU user reorders things; the test's own uploads must therefore be ordered before stream `s` reads them (this
// build uses per-thread default streams, so a helper's cudaMemcpy runs on the calling thread's stream, not on `s`).
__global__ void load_kernel(float * out, int iters) {
    float a = threadIdx.x * 1e-3f, b = 1.0001f;
    for (int i = 0; i < iters; ++i) a = fmaf(a, b, 1e-7f);
    out[blockIdx.x * blockDim.x + threadIdx.x] = a;
}
int gpu_load(double seconds) {
    float * out; if (cudaMalloc(&out, size_t(1024) * 1024 * 4) != cudaSuccess) return 1;
    prctl(PR_SET_PDEATHSIG, SIGKILL);  // never outlive the test, whatever way it exits
    const pid_t parent = getppid();
    for (const auto t0 = clock(); double(clock() - t0) / CLOCKS_PER_SEC < seconds && getppid() == parent;) {
        for (int k = 0; k < 4; ++k) load_kernel<<<1024, 1024>>>(out, 200000);  // a queue of long kernels, as a GEMM loop
        if (cudaDeviceSynchronize() != cudaSuccess) return 1;
    }
    return 0;
}
void check(bool c, const std::string & what) { if (!c) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ok = false; } }
pid_t g_load = 0;
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "cuda: %s\n", cudaGetErrorString(e));
        if (g_load > 0) kill(g_load, SIGKILL);
        std::exit(2);
    }
}
// Uploads run on the calling thread's default stream (this build: per-thread default streams), as every helper copy does.
// A spin kernel goes first there: the copy lands late, as it does when another process holds the GPU, so a reader on
// `s` that were not ordered after the upload would read the poisoned allocation on every run (c2f30376: illegal memory
// access in xw_moe_build_dedup). The helper therefore waits for its stream before returning.
__global__ void spin_kernel(long long cycles) { const long long t0 = clock64(); while (clock64() - t0 < cycles) {} }
void late_copy(void * d, const void * h, size_t b) {
    spin_kernel<<<1, 1, 0, cudaStreamPerThread>>>(4000000LL);
    ck(cudaGetLastError());
    ck(cudaMemcpyAsync(d, h, b, cudaMemcpyHostToDevice, cudaStreamPerThread));
    ck(cudaStreamSynchronize(cudaStreamPerThread));  // the data is on the device before any stream reads it
}
template <class T> T * up(const std::vector<T> & h) { T * d; ck(cudaMalloc(&d, h.size() * sizeof(T))); ck(cudaMemset(d, 0xFF, h.size() * sizeof(T))); late_copy(d, h.data(), h.size() * sizeof(T)); return d; }
template <class T> std::vector<T> down(const T * d, size_t n) { std::vector<T> h(n); ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
}  // namespace

int main(int argc, char ** argv) try {
    tqllm::skip_test_without_mma("x3_moe");
    if (argc > 1 && std::string(argv[1]) == "--gpu-load") return gpu_load(argc > 2 ? std::atof(argv[2]) : 120.0);
    pid_t load = 0;
    {
        char arg0[] = "--gpu-load";
        char * child[] = {argv[0], arg0, nullptr};
        if (posix_spawn(&load, "/proc/self/exe", nullptr, nullptr, child, environ) != 0) load = 0;
        else usleep(1500 * 1000);  // let it reach the GPU first
    }
    g_load = load;
    struct StopLoad { pid_t p; ~StopLoad() { if (p > 0) { kill(p, SIGTERM); waitpid(p, nullptr, 0); } } } stop_load{load};
    std::printf("x3_moe: %s\n", load > 0 ? "a second process keeps the GPU busy" : "no GPU load process (spawn failed)");
    const int E = 6, topk = 2;
    const int K[E] = {2, 3, 2, 2, 3, 2};
    const WeightFormat * wf = weight_format(GGML_X3);
    check(wf && wf->has_expert_matvec() && wf->has_expert_dedup(), "x3 format with expert matvec and dedup");
    cudaStream_t s; ck(cudaStreamCreate(&s));

    auto upload = [](const void * h, size_t b) -> const void * { void * d; ck(cudaMalloc(&d, b)); late_copy(d, h, b); return d; };

    {   // Cold NB=2 (> 48 KB dynamic SMEM) CUDA graph capture on fresh codec KH=7 before any eager NB=2 launch on KH=7:
        // verifies build_bank() -> moe_warm() arms > 48 KB dynamic SMEM outside graph capture.
        const uint32_t saved_g = g;
        g = 0x51C01D7u;
        const int cr = 512, cc = 3072, cE = 8, cN = 16, cK = 8, cA = cN * cK;
        std::vector<char> raw7;
        for (int e = 0; e < cE; ++e) {
            const uint32_t words = 56u;  // KH = 7
            const X3Record rec = x3_record_make(cr, cc, words, X3_CODEC_MUL1);
            raw7.insert(raw7.end(), reinterpret_cast<const char *>(&rec), reinterpret_cast<const char *>(&rec) + sizeof rec);
            for (size_t i = 0; i < size_t(cr / 16) * (cc / 16) * words; ++i) {
                const uint16_t w = uint16_t(lcg() >> 16);
                raw7.insert(raw7.end(), reinterpret_cast<const char *>(&w), reinterpret_cast<const char *>(&w) + 2);
            }
            for (int i = 0; i < cc + cr; ++i) {
                const __half h = __float2half(0.5f + std::fabs(rnd()));
                raw7.insert(raw7.end(), reinterpret_cast<const char *>(&h), reinterpret_cast<const char *>(&h) + 2);
            }
        }
        const Mat m7 = wf->load(raw7, cr * cE, cc, upload, s);
        std::vector<int> cids(static_cast<size_t>(cA));
        for (int t = 0; t < cN; ++t)
            for (int k = 0; k < cK; ++k) cids[size_t(t * cK + k)] = (t * 5 + k) % cE;
        std::vector<__half> cx(size_t(cN) * size_t(cc));
        for (auto & v : cx) v = __float2half(rnd());
        __half * dcx = up(cx); int * dci = up(cids);
        const size_t cel = size_t(cA) * size_t(cr);
        __nv_bfloat16 * cy = nullptr, * cref = nullptr;
        ck(cudaMalloc(&cy, cel * 2)); ck(cudaMalloc(&cref, cel * 2));
        ck(cudaMemsetAsync(cy, 0xA5, cel * 2, s)); ck(cudaMemsetAsync(cref, 0xA5, cel * 2, s));
        ck(cudaStreamSynchronize(s));
        // Capture NB=2 (16 * 8 = 128 parts, smem = 53,536 B > 48 KB) cold before any eager NB=2 launch on KH=7!
        GraphExec gx_cold(instantiate_graph(capture_graph(s, [&]() {
            wf->expert_matvec(m7, dcx, cy, cr, dci, cN, cK, false, s);
        })));
        ck(cudaGraphLaunch(gx_cold.get(), s));
        for (int t = 0; t < cN; ++t)
            wf->expert_matvec(m7, dcx + size_t(t) * cc, cref + size_t(t * cK) * cr, cr, dci + t * cK, 1, cK, false, s);
        ck(cudaStreamSynchronize(s));
        const auto cgot = down(cy, cel), cwant = down(cref, cel);
        check(std::memcmp(cgot.data(), cwant.data(), cel * 2) == 0,
              "cold NB=2 (>48 KB smem) CUDA graph capture/replay on fresh KH=7 codec == n=1 bit-for-bit");
        cudaFree(dcx); cudaFree(dci); cudaFree(cy); cudaFree(cref);
        g = saved_g;
    }

    auto run_bank = [&](int rows, int cols) {
        auto build_raw = [&]() {
            std::vector<char> r;
            for (int e = 0; e < E; ++e) {
                const uint32_t words = 16 * uint32_t(K[e]);
                const X3Record rec = x3_record_make(rows, cols, words, X3_CODEC_MUL1);
                r.insert(r.end(), reinterpret_cast<const char *>(&rec), reinterpret_cast<const char *>(&rec) + sizeof rec);
                for (size_t i = 0; i < size_t(rows / 16) * (cols / 16) * words; ++i) { const uint16_t w = uint16_t(lcg() >> 16); r.insert(r.end(), reinterpret_cast<const char *>(&w), reinterpret_cast<const char *>(&w) + 2); }
                for (int i = 0; i < cols + rows; ++i) { const __half h = __float2half(0.5f + std::fabs(rnd())); r.insert(r.end(), reinterpret_cast<const char *>(&h), reinterpret_cast<const char *>(&h) + 2); }
            }
            return r;
        };
        const std::vector<char> raw = build_raw();
        const Mat m = wf->load(raw, rows * E, cols, upload, s);
        // host reference weights: each expert's [rows][cols] from dequant_rows (dequant_h writes all parts row-stacked)
        __half * wd; ck(cudaMalloc(&wd, size_t(E) * rows * cols * 2));
        wf->dequant_h(m, wd, s); ck(cudaStreamSynchronize(s));
        std::vector<__half> W = down(wd, size_t(E) * rows * cols);
        {   // CPU cpu_x3 exactness vs GPU dequant_h across every expert (both K=2 and K=3) and m=3 tokens.
            constexpr int M_CPU = 3;
            std::vector<std::vector<float>> xs(M_CPU, std::vector<float>(size_t(cols)));
            std::vector<const float *> x_ptrs(M_CPU);
            for (int t = 0; t < M_CPU; ++t) {
                for (int c = 0; c < cols; ++c) xs[size_t(t)][size_t(c)] = rnd();
                x_ptrs[size_t(t)] = xs[size_t(t)].data();
            }
            size_t off = 0;
            for (int e = 0; e < E; ++e) {
                const size_t body_bytes = size_t(rows / 16) * size_t(cols / 16) * size_t(16 * K[e]) * 2u +
                                          (size_t(rows) + size_t(cols)) * 2u;
                cpu::X3BodyView v;
                check(cpu::x3_body_parse(raw.data() + off + sizeof(X3Record), body_bytes, rows, cols, v),
                      "cpu_x3 parses X3Record body");
                cpu::X3PackedInput xp;
                cpu::x3_pack_inputs(x_ptrs.data(), M_CPU, v.suh, cols, xp);
                std::vector<std::vector<float>> y_cpu(M_CPU, std::vector<float>(size_t(rows), 0.0f));
                std::vector<float *> y_ptrs(M_CPU);
                for (int blk = 0; blk < rows / 128; ++blk) {
                    for (int t = 0; t < M_CPU; ++t) y_ptrs[size_t(t)] = y_cpu[size_t(t)].data() + blk * 128;
                    cpu::x3_matmul_block(v, xp, blk, y_ptrs.data());
                }
                double e2 = 0.0, r2 = 0.0;
                for (int t = 0; t < M_CPU; ++t) {
                    for (int r = 0; r < rows; ++r) {
                        double ref = 0.0;
                        const __half * wr = W.data() + (size_t(e) * rows + size_t(r)) * size_t(cols);
                        for (int c = 0; c < cols; ++c) ref += double(__half2float(wr[c])) * double(xs[size_t(t)][size_t(c)]);
                        const double d = double(y_cpu[size_t(t)][size_t(r)]) - ref;
                        e2 += d * d;
                        r2 += ref * ref;
                    }
                }
                const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
                check(rel < 2e-3, "cpu_x3 vs GPU dequant_h expert " + std::to_string(e) + " rel_rms=" + std::to_string(rel));
                off += sizeof(X3Record) + body_bytes;
            }
        }
        std::printf("x3_moe bank %dx%d: routed kparts %d (%d slices/item), prompt kparts %d\n", rows, cols,
                    x3::xw_moe_kparts(cols), cols / 16 / x3::xw_moe_kparts(cols), x3::xw_pmoe_kparts(cols));
        check(cols / 16 / x3::xw_moe_kparts(cols) <= x3::XW_MOE_MAX_ITEM_SLICES, "routed item within the slice bound");

        const int N = 6;
        std::vector<int> ids(N * topk);
        for (int t = 0; t < N; ++t) { ids[t * topk] = (t * 5 + 1) % E; ids[t * topk + 1] = (t * 3 + 4) % E; }  // K2 and K3 mixed
        for (int per_slot = 0; per_slot < 2; ++per_slot) {
            const int xr = per_slot ? N * topk : N;
            std::vector<__half> x(size_t(xr) * cols);
            for (auto & v : x) v = __float2half(rnd());
            __half * dx = up(x); int * di = up(ids);
            __nv_bfloat16 * dy; ck(cudaMalloc(&dy, size_t(N) * topk * rows * 2));
            // poison: the verify path writes y [assignment][rows] from the out launch itself, so every row must be set
            ck(cudaMemsetAsync(dy, 0xA5, size_t(N) * topk * rows * 2, s));  // on s: ordered before the writes it poisons
            wf->expert_matvec(m, dx, dy, rows, di, N, topk, per_slot != 0, s); ck(cudaStreamSynchronize(s));
            const auto y = down(dy, size_t(N) * topk * rows);
            double err = 0, ref2 = 0;
            for (int i = 0; i < N * topk; ++i) {
                const int e = ids[i];
                const __half * xi = x.data() + size_t(per_slot ? i : i / topk) * cols;
                for (int r = 0; r < rows; ++r) {
                    double a = 0;
                    for (int c = 0; c < cols; ++c) a += double(__half2float(W[(size_t(e) * rows + r) * cols + c])) * __half2float(xi[c]);
                    const double d = double(__bfloat162float(y[size_t(i) * rows + r])) - a;
                    err += d * d; ref2 += a * a;
                }
            }
            const double rel = std::sqrt(err / ref2);
            std::printf("x3_moe per_slot=%d rel_rms %.2e\n", per_slot, rel);
            check(rel < 1e-2, "expert matvec vs host GEMV of dequant_rows");
            // every token alone == that token inside the batch, bit for bit (the verify path's out launch writes the
            // assignment rows itself through the build's inverse slot map, so a wrong map shows up here)
            __nv_bfloat16 * dy1; ck(cudaMalloc(&dy1, size_t(topk) * rows * 2));
            for (int t = 0; t < N; ++t) {
                const __half * xt = dx + size_t(per_slot ? t * topk : t) * cols;
                wf->expert_matvec(m, xt, dy1, rows, di + size_t(t) * topk, 1, topk, per_slot != 0, s);
                ck(cudaStreamSynchronize(s));
                const auto y1 = down(dy1, size_t(topk) * rows);
                check(std::memcmp(y1.data(), y.data() + size_t(t) * topk * rows, y1.size() * 2) == 0, "n = 1 bit-identical to the batch");
            }
            // split launches (hot / cold banks, the Flash-Next decode split path): two calls into one output, each with id -1
            // for the other's assignments. A -1 has no part (no bank read) and writes nothing: together they give y's bits,
            // alone (n = 1) and as a verify block (n = N)
            for (int nn : {1, N}) {
                for (int t0 = 0; t0 < N; t0 += nn) {
                    const size_t A = size_t(nn) * topk;
                    std::vector<int> p0(ids.begin() + long(t0 * topk), ids.begin() + long(t0 * topk + A)), p1(p0);
                    for (size_t a = 0; a < A; ++a) ((a + size_t(t0)) % 2 ? p0 : p1)[a] = -1;
                    int * d0 = up(p0), * d1 = up(p1);
                    const __half * xt = dx + size_t(per_slot ? t0 * topk : t0) * cols;
                    __nv_bfloat16 * ds; ck(cudaMalloc(&ds, A * rows * 2)); ck(cudaMemsetAsync(ds, 0xA5, A * rows * 2, s));
                    wf->expert_matvec(m, xt, ds, rows, d0, nn, topk, per_slot != 0, s); ck(cudaStreamSynchronize(s));
                    const auto half = down(ds, A * rows);
                    bool untouched = true;
                    for (size_t a = 0; a < A; ++a) if (p0[a] < 0)
                        for (int r = 0; r < rows; ++r) { uint16_t v; std::memcpy(&v, &half[a * rows + r], 2); untouched &= v == 0xA5A5; }
                    check(untouched, "expert_matvec leaves assignments with id -1 untouched");
                    wf->expert_matvec(m, xt, ds, rows, d1, nn, topk, per_slot != 0, s); ck(cudaStreamSynchronize(s));
                    const auto both = down(ds, A * rows);
                    check(std::memcmp(both.data(), y.data() + size_t(t0) * topk * rows, both.size() * 2) == 0,
                          "two launches with ids -1 for the other's assignments == one launch, bit for bit");
                    cudaFree(d0); cudaFree(d1); cudaFree(ds);
                }
            }
            std::printf("x3_moe per_slot=%d split launches (ids -1): n = 1 and n = %d bit-identical\n", per_slot, N);
            // prompt path: grouped by expert (moe_group's layout: groups [experts][N] of assignments) -> same outputs
            std::vector<int> counts(E, 0), groups(size_t(E) * N, -1);
            for (int a = 0; a < N * topk; ++a) groups[size_t(ids[a]) * N + counts[size_t(ids[a])]++] = a;
            int * dc = up(counts); int * dg = up(groups);
            __nv_bfloat16 * dyg; ck(cudaMalloc(&dyg, size_t(N) * topk * rows * 2));
            check(wf->expert_gemm(m, dx, dyg, rows, dc, dg, N, E, topk, per_slot != 0, s), "x3 expert_gemm available");
            ck(cudaStreamSynchronize(s));
            const auto yg = down(dyg, size_t(N) * topk * rows);
            // Host-counts path skips the D2H counts sync and must be bit-identical to expert_gemm().
            ck(cudaMemsetAsync(dyg, 0xA5, size_t(N) * topk * rows * 2, s));
            check(wf->expert_gemm_with_host_counts(m, dx, dyg, rows, nullptr, counts.data(), dg, N, E, topk, per_slot != 0, s),
                  "x3 expert_gemm_with_host_counts available");
            ck(cudaStreamSynchronize(s));
            const auto ygh = down(dyg, size_t(N) * topk * rows);
            check(std::memcmp(yg.data(), ygh.data(), yg.size() * 2) == 0,
                  "expert_gemm_with_host_counts == expert_gemm, bit for bit");
            double ge = 0, g2 = 0;
            for (size_t i = 0; i < yg.size(); ++i) { const double a = __bfloat162float(y[i]), b = __bfloat162float(yg[i]); ge += (a - b) * (a - b); g2 += a * a; }
            std::printf("x3_moe per_slot=%d expert_gemm vs matvec rel_rms %.2e\n", per_slot, std::sqrt(ge / g2));
            check(std::sqrt(ge / g2) < 1e-2, "expert_gemm vs expert_matvec");
            // layer-major prompt (MiniMax forward_lm): one expert_gemm over all tokens == one per chunk of them
            double ce = 0;
            for (int t0 = 0; t0 < N; t0 += 4) {
                const int n = std::min(4, N - t0);
                std::vector<int> cc(E, 0), cg(size_t(E) * n, -1);
                for (int a = 0; a < n * topk; ++a) { const int e = ids[size_t(t0) * topk + a]; cg[size_t(e) * n + cc[size_t(e)]++] = a; }
                int * dcc = up(cc); int * dcg = up(cg);
                __nv_bfloat16 * dyc; ck(cudaMalloc(&dyc, size_t(n) * topk * rows * 2));
                const __half * xc = dx + size_t(per_slot ? t0 * topk : t0) * cols;
                check(wf->expert_gemm(m, xc, dyc, rows, dcc, dcg, n, E, topk, per_slot != 0, s), "x3 expert_gemm on a chunk");
                ck(cudaStreamSynchronize(s));
                const auto yc = down(dyc, size_t(n) * topk * rows);
                for (size_t i = 0; i < yc.size(); ++i) {
                    const double a = __bfloat162float(yg[size_t(t0) * topk * rows + i]), b = __bfloat162float(yc[i]);
                    ce += (a - b) * (a - b);
                }
                cudaFree(dcc); cudaFree(dcg); cudaFree(dyc);
            }
            std::printf("x3_moe per_slot=%d expert_gemm all tokens vs per chunk rel_rms %.2e\n", per_slot, std::sqrt(ce / g2));
            check(std::sqrt(ce / g2) < 1e-3, "expert_gemm over all tokens == per chunk");
            cudaFree(dc); cudaFree(dg); cudaFree(dyg);
            cudaFree(dx); cudaFree(di); cudaFree(dy); cudaFree(dy1);
        }
        {  // a prompt chunk wide enough for several passes per expert and several lists per codec (> XW_MOE_MAX_PARTS
           // parts): expert_gemm against expert_matvec of each token alone
            const int NT = 1200;
            std::vector<int> bid(size_t(NT) * topk);
            for (int t = 0; t < NT; ++t) { bid[size_t(t) * topk] = int(lcg() % E); bid[size_t(t) * topk + 1] = (bid[size_t(t) * topk] + 1 + int(lcg() % (E - 1))) % E; }
            for (int per_slot = 0; per_slot < 2; ++per_slot) {
                const int xr = per_slot ? NT * topk : NT;
                std::vector<__half> x(size_t(xr) * cols);
                for (auto & v : x) v = __float2half(rnd());
                __half * dx = up(x); int * di = up(bid);
                __nv_bfloat16 * dy; ck(cudaMalloc(&dy, size_t(NT) * topk * rows * 2));
                for (int t = 0; t < NT; ++t)
                    wf->expert_matvec(m, dx + size_t(per_slot ? t * topk : t) * cols, dy + size_t(t) * topk * rows, rows,
                                      di + size_t(t) * topk, 1, topk, per_slot != 0, s);
                std::vector<int> counts(E, 0), groups(size_t(E) * NT * topk, -1);
                for (int a = 0; a < NT * topk; ++a) groups[size_t(bid[size_t(a)]) * NT * topk + counts[size_t(bid[size_t(a)])]++] = a;
                int * dc = up(counts); int * dg = up(groups);
                __nv_bfloat16 * dyg; ck(cudaMalloc(&dyg, size_t(NT) * topk * rows * 2));
                check(wf->expert_gemm(m, dx, dyg, rows, dc, dg, NT * topk, E, topk, per_slot != 0, s), "x3 expert_gemm, wide chunk");
                ck(cudaStreamSynchronize(s));
                const auto a = down(dy, size_t(NT) * topk * rows), b = down(dyg, size_t(NT) * topk * rows);
                double e2 = 0, r2 = 0;
                for (size_t i = 0; i < a.size(); ++i) { const double u = __bfloat162float(a[i]), v = __bfloat162float(b[i]); e2 += (u - v) * (u - v); r2 += u * u; }
                std::printf("x3_moe per_slot=%d wide chunk (%d tokens, most %d per expert): expert_gemm vs expert_matvec rel_rms %.2e\n", per_slot,
                            NT, *std::max_element(counts.begin(), counts.end()), std::sqrt(e2 / r2));
                // the prompt lists run each column's whole k range in one warp: the same products, another fp32 summation order
                check(std::sqrt(e2 / r2) < 2e-3, "wide chunk: expert_gemm vs per-token expert_matvec");
                cudaFree(dx); cudaFree(di); cudaFree(dy); cudaFree(dc); cudaFree(dg); cudaFree(dyg);
            }
        }
        {   // deterministic wide/narrow pmoe boundary counts: {1, 32} -> narrow, {33, 45} -> partial wide,
            // {64} -> exact full wide, {75} -> 64 wide + 11 narrow remainder (poisoned output checks full coverage).
            const int bcnt[E] = {1, 32, 33, 45, 64, 75};
            const int cap_b = 75;
            int total_a = 0;
            for (int e = 0; e < E; ++e) total_a += bcnt[e];
            std::vector<int> counts(bcnt, bcnt + E), groups(size_t(E) * cap_b, -1);
            std::vector<int> ids_b(static_cast<size_t>(total_a), 0);
            int cur_a = 0;
            for (int e = 0; e < E; ++e) {
                for (int i = 0; i < bcnt[e]; ++i) {
                    groups[size_t(e) * cap_b + i] = cur_a;
                    ids_b[size_t(cur_a)] = e;
                    ++cur_a;
                }
            }
            std::vector<__half> xb(size_t(total_a) * cols);
            for (auto & v : xb) v = __float2half(rnd());
            __half * dxb = up(xb);
            int * dgb = up(groups), * dib = up(ids_b);
            __nv_bfloat16 * dy_ref, * dy_b;
            ck(cudaMalloc(&dy_ref, size_t(total_a) * rows * 2));
            ck(cudaMalloc(&dy_b, size_t(total_a) * rows * 2));
            ck(cudaMemsetAsync(dy_b, 0xA5, size_t(total_a) * rows * 2, s));
            for (int a = 0; a < total_a; ++a)
                wf->expert_matvec(m, dxb + size_t(a) * cols, dy_ref + size_t(a) * rows, rows, dib + a, 1, 1, true, s);
            check(wf->expert_gemm_with_host_counts(m, dxb, dy_b, rows, nullptr, counts.data(), dgb, cap_b, E, 1, true, s),
                  "wide/narrow boundary expert_gemm_with_host_counts");
            ck(cudaStreamSynchronize(s));
            const auto r_ref = down(dy_ref, size_t(total_a) * rows), r_got = down(dy_b, size_t(total_a) * rows);
            double e2 = 0, r2 = 0;
            for (size_t i = 0; i < r_ref.size(); ++i) {
                const double u = __bfloat162float(r_ref[i]), v = __bfloat162float(r_got[i]);
                e2 += (u - v) * (u - v); r2 += u * u;
            }
            const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
            std::printf("x3_moe pmoe wide/narrow boundary {1,32,33,45,64,75}: rel_rms %.2e\n", rel);
            // the x3v decode kernels (TQLLM_DEBUG=x3v, no matvec_ld) round to FP16 on the way
            check(rel < (wf->has_matvec_ld() ? 1e-4 : 3e-3), "wide/narrow boundary exact vs expert_matvec");
            cudaFree(dxb); cudaFree(dgb); cudaFree(dib); cudaFree(dy_ref); cudaFree(dy_b);
        }
        {   // a verify block wider than the engine's default 8 (a DSpark block past 7 is verified in one forward, 4c):
            // every column of a 12-column block is still that token's own bits, both input modes.
            const int NW = 12;
            std::vector<int> wid(size_t(NW) * topk);
            for (int t = 0; t < NW; ++t) { wid[size_t(t) * topk] = (t * 5 + 1) % E; wid[size_t(t) * topk + 1] = (t * 3 + 4) % E; }
            for (int per_slot = 0; per_slot < 2; ++per_slot) {
                const int xr = NW * topk;
                std::vector<__half> x(size_t(per_slot ? xr : NW) * cols);
                for (auto & v : x) v = __float2half(rnd());
                __half * dx = up(x); int * di = up(wid);
                __nv_bfloat16 * dy, * dy1;
                ck(cudaMalloc(&dy, size_t(NW) * topk * rows * 2));
                ck(cudaMemsetAsync(dy, 0xA5, size_t(NW) * topk * rows * 2, s));   // every assignment row must be written
                ck(cudaMalloc(&dy1, size_t(topk) * rows * 2));
                wf->expert_matvec(m, dx, dy, rows, di, NW, topk, per_slot != 0, s);
                int same = 0;
                for (int t = 0; t < NW; ++t) {
                    const __half * xt = dx + size_t(per_slot ? t * topk : t) * cols;
                    wf->expert_matvec(m, xt, dy1, rows, di + size_t(t) * topk, 1, topk, per_slot != 0, s);
                    ck(cudaStreamSynchronize(s));
                    const auto y1 = down(dy1, size_t(topk) * rows);
                    const auto yb = down(dy, size_t(NW) * topk * rows);
                    same += std::memcmp(y1.data(), yb.data() + size_t(t) * topk * rows, y1.size() * 2) == 0;
                }
                check(same == NW, "n = 12 verify block: every token alone bit-identical to the block");
                std::printf("x3_moe per_slot=%d wide verify block: %d / %d tokens bit-identical\n", per_slot, same, NW);
                cudaFree(dx); cudaFree(di); cudaFree(dy); cudaFree(dy1);
            }
        }
        {   // gate + up in ONE pass (expert_matvec2) == the two calls, bit for bit, plain decode and a verify block. The
            // second matrix is a different bank, so a wrong bank index or up-half offset cannot pass; the output is one
            // allocation with the up half `n * topk * rows` elements behind the gate half, poisoned first. A pair whose
            // banks cannot share one pass throws (the caller falls back to two calls), so no throw means the one-pass
            // path is the one that ran.
            const Mat m2 = wf->load(build_raw(), rows * E, cols, upload, s);
            for (int n : {1, 4, 12}) {
                std::vector<int> pid(size_t(n) * topk);
                for (size_t a = 0; a < pid.size(); ++a) pid[a] = int((a * 5 + 1) % E);
                std::vector<__half> x(size_t(n) * cols);
                for (auto & v : x) v = __float2half(rnd());
                __half * dx = up(x); int * di = up(pid);
                const size_t el = size_t(n) * topk * rows;
                __nv_bfloat16 * p1, * p2;
                ck(cudaMalloc(&p1, 2 * el * 2)); ck(cudaMemsetAsync(p1, 0xA5, 2 * el * 2, s));
                ck(cudaMalloc(&p2, 2 * el * 2)); ck(cudaMemsetAsync(p2, 0xA5, 2 * el * 2, s));
                bool paired = true;
                try { wf->expert_matvec2(m, m2, dx, p1, p1 + el, rows, di, n, topk, s); }
                catch (const std::exception & e) { paired = false; std::printf("x3_moe paired n=%d refused: %s\n", n, e.what()); }
                check(paired, "expert_matvec2 takes the one-pass path for a pairable bank");
                wf->expert_matvec(m, dx, p2, rows, di, n, topk, false, s);
                wf->expert_matvec(m2, dx, p2 + el, rows, di, n, topk, false, s);
                ck(cudaStreamSynchronize(s));
                const auto one = down(p1, 2 * el), two = down(p2, 2 * el);
                check(std::memcmp(one.data(), two.data(), one.size() * 2) == 0, "expert_matvec2 == two expert_matvec calls");
                std::printf("x3_moe paired n=%d: one pass == two calls, bit for bit\n", n);
                // Hit/miss -1-masked split (used by verify overlap) must also be bit-identical to one pass.
                if (n > 1) {
                    std::vector<int> h_id(pid.size(), -1), m_id(pid.size(), -1);
                    for (size_t a = 0; a < pid.size(); ++a) {
                        if ((a & 1u) == 0) h_id[a] = pid[a];
                        else m_id[a] = pid[a];
                    }
                    int * dhi = up(h_id); int * dmi = up(m_id);
                    ck(cudaMemsetAsync(p1, 0xA5, 2 * el * 2, s));
                    wf->expert_matvec2(m, m2, dx, p1, p1 + el, rows, dhi, n, topk, s);
                    wf->expert_matvec2(m, m2, dx, p1, p1 + el, rows, dmi, n, topk, s);
                    ck(cudaStreamSynchronize(s));
                    const auto split_out = down(p1, 2 * el);
                    check(std::memcmp(split_out.data(), two.data(), two.size() * 2) == 0,
                          "expert_matvec2 hit/miss -1 split == single pass");
                    // Also check per_slot_input = true (down projection).
                    std::vector<__half> xp(size_t(n) * topk * cols);
                    for (auto & v : xp) v = __float2half(rnd());
                    __half * dxp = up(xp);
                    __nv_bfloat16 * dp_ref, * dp_sp;
                    ck(cudaMalloc(&dp_ref, el * 2)); ck(cudaMalloc(&dp_sp, el * 2));
                    ck(cudaMemsetAsync(dp_sp, 0xA5, el * 2, s));
                    wf->expert_matvec(m, dxp, dp_ref, rows, di, n, topk, true, s);
                    wf->expert_matvec(m, dxp, dp_sp, rows, dhi, n, topk, true, s);
                    wf->expert_matvec(m, dxp, dp_sp, rows, dmi, n, topk, true, s);
                    ck(cudaStreamSynchronize(s));
                    const auto dr = down(dp_ref, el), ds = down(dp_sp, el);
                    check(std::memcmp(dr.data(), ds.data(), dr.size() * 2) == 0,
                          "expert_matvec per_slot hit/miss -1 split == single pass");
                    cudaFree(dhi); cudaFree(dmi); cudaFree(dxp); cudaFree(dp_ref); cudaFree(dp_sp);
                }
                cudaFree(dx); cudaFree(di); cudaFree(p1); cudaFree(p2);
            }
        }
        {   // two streams at once: the engine API takes a stream, so expert_matvec2 on stream s and on another stream may run
            // concurrently (the shared routed-expert scratch must not let one call read the other's part lists). Rounds
            // with jittered spins in front of each call, every output bit-identical to the same call alone.
            const Mat m2 = wf->load(build_raw(), rows * E, cols, upload, s), m3 = wf->load(build_raw(), rows * E, cols, upload, s);
            cudaStream_t s2; ck(cudaStreamCreate(&s2));
            for (int n : {1, 12}) {
                std::vector<int> ia(size_t(n) * topk), ib(ia.size());
                for (size_t a = 0; a < ia.size(); ++a) { ia[a] = int((a * 5 + 1) % E); ib[a] = int((a * 3 + 2) % E); }
                std::vector<__half> x(size_t(n) * cols);
                for (auto & v : x) v = __float2half(rnd());
                __half * dx = up(x); int * da = up(ia), * db = up(ib);
                const size_t el = size_t(n) * topk * rows;
                __nv_bfloat16 * ya, * yb;
                ck(cudaMalloc(&ya, 2 * el * 2)); ck(cudaMalloc(&yb, 2 * el * 2));
                wf->expert_matvec2(m, m2, dx, ya, ya + el, rows, da, n, topk, s);
                wf->expert_matvec2(m3, m, dx, yb, yb + el, rows, db, n, topk, s);
                ck(cudaStreamSynchronize(s));
                const auto ra = down(ya, 2 * el), rb = down(yb, 2 * el);
                int bad = 0;
                for (int round = 0; round < 200; ++round) {
                    ck(cudaMemsetAsync(ya, 0xA5, 2 * el * 2, s)); ck(cudaMemsetAsync(yb, 0xA5, 2 * el * 2, s2));
                    spin_kernel<<<1, 1, 0, s>>>(static_cast<long long>(lcg() % 300000)); spin_kernel<<<1, 1, 0, s2>>>(static_cast<long long>(lcg() % 300000));
                    wf->expert_matvec2(m, m2, dx, ya, ya + el, rows, da, n, topk, s);
                    wf->expert_matvec2(m3, m, dx, yb, yb + el, rows, db, n, topk, s2);
                    ck(cudaStreamSynchronize(s)); ck(cudaStreamSynchronize(s2));
                    const auto oa = down(ya, 2 * el), ob = down(yb, 2 * el);
                    bad += std::memcmp(oa.data(), ra.data(), oa.size() * 2) != 0 || std::memcmp(ob.data(), rb.data(), ob.size() * 2) != 0;
                }
                std::printf("x3_moe two streams n=%d: %d of 200 rounds differ from the calls alone\n", n, bad);
                check(bad == 0, "expert_matvec2 on two streams at once == each call alone");
                cudaFree(dx); cudaFree(da); cudaFree(db); cudaFree(ya); cudaFree(yb);
            }
            ck(cudaStreamDestroy(s2));
        }
        {   // Wide paired verify (n = 8, topk = 8 -> 2 * 8 * 8 = 128 == XW_MOE_MAX_PARTS) + independent ya / yb
            // (including yb < ya), plus full expert_matvec_dedup / expert_matvec_dedup2 coverage:
            // - variable cnt in [1..8], interleaved slot = -1 / cnt = 0 skipped groups, empty & all-skipped calls
            // - chunked groups > XW_MOE_MAX_PARTS (160 for both dedup and dedup2)
            // - non-pairable bank fallback and foreign-format guard in expert_matvec_dedup2
            // - NB=2 full-width n=16, topk=8 (128 parts, >48 KB dynamic SMEM)
            // - RAII CUDA graph capture/replay (dedup + dedup2) and distinct-input 2-stream concurrency
            const uint32_t saved_g = g;
            const Mat m2 = wf->load(build_raw(), rows * E, cols, upload, s);
            {   // n = 8, topk = 8 paired one-pass check (2 * 8 * 8 = 128 == XW_MOE_MAX_PARTS) with kExp = 10 >= WK
                // (distinct experts per token, as in real top-k routing) and reversed ya / yb allocations (yb < ya).
                constexpr int kExp = 10, WN = 8, WK = 8;
                const int WA = WN * WK;
                auto build_raw_e8 = [&]() {
                    std::vector<char> r;
                    for (int e = 0; e < kExp; ++e) {
                        const uint32_t words = 16u * uint32_t((e % 3 == 1) ? 3 : 2);
                        const X3Record rec = x3_record_make(rows, cols, words, X3_CODEC_MUL1);
                        r.insert(r.end(), reinterpret_cast<const char *>(&rec), reinterpret_cast<const char *>(&rec) + sizeof rec);
                        for (size_t i = 0; i < size_t(rows / 16) * (cols / 16) * words; ++i) {
                            const uint16_t w = uint16_t(lcg() >> 16);
                            r.insert(r.end(), reinterpret_cast<const char *>(&w), reinterpret_cast<const char *>(&w) + 2);
                        }
                        for (int i = 0; i < cols + rows; ++i) {
                            const __half h = __float2half(0.5f + std::fabs(rnd()));
                            r.insert(r.end(), reinterpret_cast<const char *>(&h), reinterpret_cast<const char *>(&h) + 2);
                        }
                    }
                    return r;
                };
                const Mat ma8 = wf->load(build_raw_e8(), rows * kExp, cols, upload, s);
                const Mat mb8 = wf->load(build_raw_e8(), rows * kExp, cols, upload, s);
                check(wf->can_expert_matvec2(ma8, mb8, rows), "kExp=10 pairable bank for n=8 topk=8");
                std::vector<int> wids(static_cast<size_t>(WA));
                for (int t = 0; t < WN; ++t) {
                    for (int k = 0; k < WK; ++k) {
                        const int a = t * WK + k;
                        wids[size_t(a)] = (a % 11 == 5) ? -1 : ((t * 3 + k) % kExp);
                    }
                }
                std::vector<__half> wx(size_t(WN) * size_t(cols));
                for (auto & v : wx) v = __float2half(rnd());
                __half * dx = up(wx); int * di = up(wids);
                const size_t el = size_t(WA) * size_t(rows);
                __nv_bfloat16 * ya = nullptr, * yb = nullptr, * refa = nullptr, * refb = nullptr;
                ck(cudaMalloc(&yb, el * 2)); ck(cudaMalloc(&ya, el * 2));
                ck(cudaMalloc(&refa, el * 2)); ck(cudaMalloc(&refb, el * 2));
                // Force reversed order when allocator placed yb above ya.
                if (yb > ya) std::swap(ya, yb);
                ck(cudaMemsetAsync(ya, 0xA5, el * 2, s)); ck(cudaMemsetAsync(yb, 0xA5, el * 2, s));
                ck(cudaMemsetAsync(refa, 0xA5, el * 2, s)); ck(cudaMemsetAsync(refb, 0xA5, el * 2, s));
                wf->expert_matvec2(ma8, mb8, dx, ya, yb, rows, di, WN, WK, s);
                for (int t = 0; t < WN; ++t) {
                    wf->expert_matvec(ma8, dx + size_t(t) * cols, refa + size_t(t * WK) * rows, rows, di + t * WK, 1, WK, false, s);
                    wf->expert_matvec(mb8, dx + size_t(t) * cols, refb + size_t(t * WK) * rows, rows, di + t * WK, 1, WK, false, s);
                }
                ck(cudaStreamSynchronize(s));
                const auto ga = down(ya, el), gb = down(yb, el), ra = down(refa, el), rb = down(refb, el);
                check(std::memcmp(ga.data(), ra.data(), el * 2) == 0 && std::memcmp(gb.data(), rb.data(), el * 2) == 0,
                      "n=8 topk=8 paired expert_matvec2 (128 parts, yb < ya) == n=1 bit-for-bit");
                cudaFree(dx); cudaFree(di); cudaFree(ya); cudaFree(yb); cudaFree(refa); cudaFree(refb);

                // n = 16, topk = 8 single-pass NB=2 check (16 * 8 = 128 == XW_MOE_MAX_PARTS, smem > 48 KB at cols=3072)
                constexpr int WN16 = 16;
                const int WA16 = WN16 * WK;
                std::vector<int> wids16(static_cast<size_t>(WA16));
                for (int t = 0; t < WN16; ++t)
                    for (int k = 0; k < WK; ++k)
                        wids16[size_t(t * WK + k)] = ((t * 7 + k) % kExp);
                std::vector<__half> wx16(size_t(WN16) * size_t(cols));
                for (auto & v : wx16) v = __float2half(rnd());
                __half * dx16 = up(wx16); int * di16 = up(wids16);
                const size_t el16 = size_t(WA16) * size_t(rows);
                __nv_bfloat16 * y16 = nullptr, * ref16 = nullptr;
                ck(cudaMalloc(&y16, el16 * 2)); ck(cudaMalloc(&ref16, el16 * 2));
                ck(cudaMemsetAsync(y16, 0xA5, el16 * 2, s)); ck(cudaMemsetAsync(ref16, 0xA5, el16 * 2, s));
                wf->expert_matvec(ma8, dx16, y16, rows, di16, WN16, WK, false, s);
                for (int t = 0; t < WN16; ++t)
                    wf->expert_matvec(ma8, dx16 + size_t(t) * cols, ref16 + size_t(t * WK) * rows, rows,
                                      di16 + t * WK, 1, WK, false, s);
                ck(cudaStreamSynchronize(s));
                const auto g16 = down(y16, el16), r16 = down(ref16, el16);
                check(std::memcmp(g16.data(), r16.data(), el16 * 2) == 0,
                      "n=16 topk=8 NB=2 expert_matvec (128 parts, >48 KB smem) == n=1 bit-for-bit");
                cudaFree(dx16); cudaFree(di16); cudaFree(y16); cudaFree(ref16);
            }
            {   // dmap dedup & dedup2: variable cnt 1..8, skipped groups, chunked > XW_MOE_MAX_PARTS, non-pairable, graph
                constexpr int DS = x3::XW_DMAP_STRIDE, DC = x3::XW_DMAP_COLS;
                const int n_tok = 32;
                const int cnt_pat[] = {1, 2, 0, 3, 1, 5, 8, 4, 1, 7, 2, 6};
                const int total_groups = 160;  // > XW_MOE_MAX_PARTS (128) for dedup and > 64 for dedup2
                std::vector<int> dm(size_t(total_groups) * DS, -1);
                std::vector<int> ref_slots, ref_in_row, ref_out_row;
                int out_cursor = 0;
                for (int gi = 0; gi < total_groups; ++gi) {
                    int * rec = dm.data() + size_t(gi) * DS;
                    std::fill_n(rec, DS, 0);
                    if (gi % 13 == 4 || gi >= total_groups - 3) {  // skipped slot = -1 (interleaved + trailing)
                        rec[0] = -1;
                        rec[1] = 2;
                        continue;
                    }
                    const int c = cnt_pat[gi % int(sizeof(cnt_pat) / sizeof(cnt_pat[0]))];
                    const int e = (gi * 5 + 1) % E;
                    rec[0] = e;
                    rec[1] = c;
                    for (int k = 0; k < c; ++k) {
                        const int in_r = (gi * 3 + k * 7) % n_tok;
                        const int out_r = out_cursor++;
                        rec[2 + k] = in_r;
                        rec[2 + DC + k] = out_r;
                        ref_slots.push_back(e);
                        ref_in_row.push_back(in_r);
                        ref_out_row.push_back(out_r);
                    }
                }
                const int n_out = out_cursor + 3;  // +3 trailing poisoned guard rows never written
                std::vector<__half> dx_h(size_t(n_tok) * size_t(cols));
                for (auto & v : dx_h) v = __float2half(rnd());
                __half * dx = up(dx_h);
                int * d_dm = up(dm);
                const size_t el = size_t(n_out) * size_t(rows);
                __nv_bfloat16 * ya = nullptr, * yb = nullptr, * y1 = nullptr, * refa = nullptr, * refb = nullptr;
                ck(cudaMalloc(&yb, el * 2)); ck(cudaMalloc(&ya, el * 2)); ck(cudaMalloc(&y1, el * 2));
                ck(cudaMalloc(&refa, el * 2)); ck(cudaMalloc(&refb, el * 2));
                if (yb > ya) std::swap(ya, yb);
                // Compute n=1 exact reference per active assignment row.
                ck(cudaMemsetAsync(refa, 0xA5, el * 2, s)); ck(cudaMemsetAsync(refb, 0xA5, el * 2, s));
                {
                    std::vector<int> one_id(1);
                    int * d_one = up(one_id);
                    for (size_t i = 0; i < ref_slots.size(); ++i) {
                        ck(cudaMemcpyAsync(d_one, &ref_slots[i], sizeof(int), cudaMemcpyHostToDevice, s));
                        wf->expert_matvec(m, dx + size_t(ref_in_row[i]) * cols, refa + size_t(ref_out_row[i]) * rows,
                                          rows, d_one, 1, 1, false, s);
                        wf->expert_matvec(m2, dx + size_t(ref_in_row[i]) * cols, refb + size_t(ref_out_row[i]) * rows,
                                          rows, d_one, 1, 1, false, s);
                    }
                    ck(cudaStreamSynchronize(s));
                    cudaFree(d_one);
                }
                const auto ra = down(refa, el), rb = down(refb, el);

                // 1) Chunked expert_matvec_dedup (160 groups > 128) & expert_matvec_dedup2 (160 groups > 64, yb < ya)
                ck(cudaMemsetAsync(y1, 0xA5, el * 2, s));
                ck(cudaMemsetAsync(ya, 0xA5, el * 2, s)); ck(cudaMemsetAsync(yb, 0xA5, el * 2, s));
                wf->expert_matvec_dedup(m, dx, y1, rows, d_dm, total_groups, s);
                wf->expert_matvec_dedup2(m, m2, dx, ya, yb, rows, d_dm, total_groups, s);
                ck(cudaStreamSynchronize(s));
                const auto g1 = down(y1, el), ga = down(ya, el), gb = down(yb, el);
                check(std::memcmp(g1.data(), ra.data(), el * 2) == 0,
                      "chunked expert_matvec_dedup (160 groups, cnt=0..8, -1 skips) == n=1 bit-for-bit");
                check(std::memcmp(ga.data(), ra.data(), el * 2) == 0 && std::memcmp(gb.data(), rb.data(), el * 2) == 0,
                      "chunked expert_matvec_dedup2 (160 groups, yb < ya) == n=1 bit-for-bit");

                // 2) Empty (groups = 0) and all-skipped (all slot = -1) calls leave poisoned output untouched
                std::vector<int> all_skip(size_t(16) * DS, -1);
                int * d_skip = up(all_skip);
                ck(cudaMemsetAsync(y1, 0xA5, el * 2, s));
                ck(cudaMemsetAsync(ya, 0xA5, el * 2, s)); ck(cudaMemsetAsync(yb, 0xA5, el * 2, s));
                wf->expert_matvec_dedup(m, dx, y1, rows, d_skip, 0, s);
                wf->expert_matvec_dedup(m, dx, y1, rows, d_skip, 16, s);
                wf->expert_matvec_dedup2(m, m2, dx, ya, yb, rows, d_skip, 0, s);
                wf->expert_matvec_dedup2(m, m2, dx, ya, yb, rows, d_skip, 16, s);
                ck(cudaStreamSynchronize(s));
                const auto s1 = down(y1, el), sa = down(ya, el), sb = down(yb, el);
                auto all_a5 = [](const std::vector<__nv_bfloat16> & v) {
                    for (const auto & x : v) { uint16_t b = 0; std::memcpy(&b, &x, 2); if (b != 0xA5A5u) return false; }
                    return true;
                };
                check(all_a5(s1) && all_a5(sa) && all_a5(sb), "dedup/dedup2 groups=0 and all-skipped leave buffer untouched");
                cudaFree(d_skip);

                // 3) Non-pairable fallback in expert_matvec_dedup2 (all-K2 bank vs mixed K2/K3 bank)
                std::vector<char> raw_k2;
                for (int e = 0; e < E; ++e) {
                    const uint32_t words = 32;  // K2 only -> different codec list than m (K2 + K3)
                    const X3Record rec = x3_record_make(rows, cols, words, X3_CODEC_MUL1);
                    raw_k2.insert(raw_k2.end(), reinterpret_cast<const char *>(&rec), reinterpret_cast<const char *>(&rec) + sizeof rec);
                    for (size_t i = 0; i < size_t(rows / 16) * (cols / 16) * words; ++i) {
                        const uint16_t w = uint16_t(lcg() >> 16);
                        raw_k2.insert(raw_k2.end(), reinterpret_cast<const char *>(&w), reinterpret_cast<const char *>(&w) + 2);
                    }
                    for (int i = 0; i < cols + rows; ++i) {
                        const __half h = __float2half(0.5f + std::fabs(rnd()));
                        raw_k2.insert(raw_k2.end(), reinterpret_cast<const char *>(&h), reinterpret_cast<const char *>(&h) + 2);
                    }
                }
                const Mat m_k2 = wf->load(raw_k2, rows * E, cols, upload, s);
                ck(cudaMemsetAsync(y1, 0xA5, el * 2, s));
                ck(cudaMemsetAsync(ya, 0xA5, el * 2, s)); ck(cudaMemsetAsync(yb, 0xA5, el * 2, s));
                wf->expert_matvec_dedup(m_k2, dx, y1, rows, d_dm, 32, s);
                wf->expert_matvec_dedup2(m, m_k2, dx, ya, yb, rows, d_dm, 32, s);
                ck(cudaStreamSynchronize(s));
                const auto np_ref_b = down(y1, el), np_got_b = down(yb, el);
                ck(cudaMemsetAsync(y1, 0xA5, el * 2, s));
                wf->expert_matvec_dedup(m, dx, y1, rows, d_dm, 32, s);
                ck(cudaStreamSynchronize(s));
                const auto np_ref_a = down(y1, el), np_got_a = down(ya, el);
                check(std::memcmp(np_got_a.data(), np_ref_a.data(), el * 2) == 0 &&
                      std::memcmp(np_got_b.data(), np_ref_b.data(), el * 2) == 0,
                      "non-pairable expert_matvec_dedup2 falls back cleanly and matches single dedup bit-for-bit");

                // 4) Foreign-format guards + invalid second bank leaves ya untouched (no partial write)
                {
                    Mat bad_m = m;
                    bad_m.fmt = nullptr;
                    bad_m.aux = reinterpret_cast<const void *>(uintptr_t(0x1234));
                    bool threw0 = false, threw1 = false, threw2 = false, threw_bad_b = false;
                    std::vector<int> one_id = {0};
                    int * d_one = up(one_id);
                    try { wf->expert_matvec(bad_m, dx, y1, rows, d_one, 1, 1, false, s); }
                    catch (const std::invalid_argument &) { threw0 = true; }
                    try { wf->expert_matvec_dedup(bad_m, dx, y1, rows, d_dm, 8, s); }
                    catch (const std::invalid_argument &) { threw1 = true; }
                    try { wf->expert_matvec_dedup2(m, bad_m, dx, ya, yb, rows, d_dm, 8, s); }
                    catch (const std::invalid_argument &) { threw2 = true; }
                    Mat bad_x3 = m;
                    bad_x3.aux = nullptr;
                    bad_x3.p = nullptr;
                    bad_x3.layout = 0;
                    ck(cudaMemsetAsync(ya, 0xA5, el * 2, s)); ck(cudaStreamSynchronize(s));
                    try { wf->expert_matvec_dedup2(m, bad_x3, dx, ya, yb, rows, d_dm, 8, s); }
                    catch (const std::runtime_error &) { threw_bad_b = true; }
                    ck(cudaStreamSynchronize(s));
                    check(threw0 && threw1 && threw2 && threw_bad_b && all_a5(down(ya, el)),
                          "foreign-format & invalid-second-bank guards throw without dereferencing aux or mutating ya");
                    cudaFree(d_one);
                }

                // 4b) n = 1 paired (yb < ya) & wide topk = 40 (> 32 threads in parallel xw_moe_build_k)
                {
                    constexpr int K40 = 40;
                    std::vector<int> ids40(K40);
                    for (int k = 0; k < K40; ++k) ids40[size_t(k)] = (k * 3 + 1) % E;
                    int * d40 = up(ids40);
                    const size_t el40 = size_t(K40) * size_t(rows);
                    __nv_bfloat16 * p_ya = nullptr, * p_yb = nullptr, * p_ra = nullptr, * p_rb = nullptr;
                    ck(cudaMalloc(&p_yb, el40 * 2)); ck(cudaMalloc(&p_ya, el40 * 2));
                    ck(cudaMalloc(&p_ra, el40 * 2)); ck(cudaMalloc(&p_rb, el40 * 2));
                    if (p_yb > p_ya) std::swap(p_ya, p_yb);
                    ck(cudaMemsetAsync(p_ya, 0xA5, el40 * 2, s)); ck(cudaMemsetAsync(p_yb, 0xA5, el40 * 2, s));
                    ck(cudaMemsetAsync(p_ra, 0xA5, el40 * 2, s)); ck(cudaMemsetAsync(p_rb, 0xA5, el40 * 2, s));
                    wf->expert_matvec2(m, m2, dx, p_ya, p_yb, rows, d40, 1, K40, s);
                    wf->expert_matvec(m, dx, p_ra, rows, d40, 1, K40, false, s);
                    wf->expert_matvec(m2, dx, p_rb, rows, d40, 1, K40, false, s);
                    ck(cudaStreamSynchronize(s));
                    const auto ga40 = down(p_ya, el40), gb40 = down(p_yb, el40);
                    const auto ra40 = down(p_ra, el40), rb40 = down(p_rb, el40);
                    check(std::memcmp(ga40.data(), ra40.data(), el40 * 2) == 0 &&
                          std::memcmp(gb40.data(), rb40.data(), el40 * 2) == 0,
                          "n=1 topk=40 (>32 threads) paired expert_matvec2 (yb < ya) == expert_matvec bit-for-bit");
                    cudaFree(d40); cudaFree(p_ya); cudaFree(p_yb); cudaFree(p_ra); cudaFree(p_rb);
                }

                // 4c) Device-built moe_dedup_maps (slots=nullptr + identity slot_iota, MiniMax M3 / DSpark pipeline):
                //     expert_matvec_dedup2 (gate+up) and per-slot expert_matvec_dedup (down) == n=1 bit-for-bit.
                {
                    constexpr int MN = 6, MK = 4, MA = MN * MK;
                    std::vector<int> mids(MA), miota(E);
                    for (int e = 0; e < E; ++e) miota[size_t(e)] = e;
                    for (int t = 0; t < MN; ++t)
                        for (int k = 0; k < MK; ++k) mids[size_t(t * MK + k)] = (t * 2 + k) % E;
                    int * d_mids = up(mids), * d_iota = up(miota);
                    int * d_mgu = nullptr, * d_mdn = nullptr;
                    ck(cudaMalloc(&d_mgu, size_t(MA) * size_t(DS) * sizeof(int)));
                    ck(cudaMalloc(&d_mdn, size_t(MA) * size_t(DS) * sizeof(int)));
                    tqllm_cuda::moe_dedup_maps(d_mids, d_iota, MA, MK, nullptr, d_mgu, d_mdn, MA, s);
                    const size_t mel = size_t(MA) * size_t(rows);
                    std::vector<__half> mact(size_t(MA) * size_t(cols));
                    for (auto & v : mact) v = __float2half(rnd());
                    __half * d_mact = up(mact);
                    __nv_bfloat16 * mga = nullptr, * mgb = nullptr, * md1 = nullptr;
                    __nv_bfloat16 * rga = nullptr, * rgb = nullptr, * rd1 = nullptr;
                    for (auto ** p : {&mga, &mgb, &md1, &rga, &rgb, &rd1}) {
                        ck(cudaMalloc(p, mel * 2));
                        ck(cudaMemsetAsync(*p, 0xA5, mel * 2, s));
                    }
                    wf->expert_matvec_dedup2(m, m2, dx, mga, mgb, rows, d_mgu, MA, s);
                    wf->expert_matvec_dedup(m, d_mact, md1, rows, d_mdn, MA, s);
                    for (int t = 0; t < MN; ++t) {
                        wf->expert_matvec(m, dx + size_t(t) * cols, rga + size_t(t * MK) * rows, rows, d_mids + t * MK, 1, MK, false, s);
                        wf->expert_matvec(m2, dx + size_t(t) * cols, rgb + size_t(t * MK) * rows, rows, d_mids + t * MK, 1, MK, false, s);
                        wf->expert_matvec(m, d_mact + size_t(t * MK) * cols, rd1 + size_t(t * MK) * rows, rows, d_mids + t * MK, 1, MK, true, s);
                    }
                    ck(cudaStreamSynchronize(s));
                    const auto g_ga = down(mga, mel), g_gb = down(mgb, mel), g_dn = down(md1, mel);
                    const auto w_ga = down(rga, mel), w_gb = down(rgb, mel), w_dn = down(rd1, mel);
                    check(std::memcmp(g_ga.data(), w_ga.data(), mel * 2) == 0 &&
                          std::memcmp(g_gb.data(), w_gb.data(), mel * 2) == 0 &&
                          std::memcmp(g_dn.data(), w_dn.data(), mel * 2) == 0,
                          "device moe_dedup_maps (slots=nullptr, identity iota) -> X3 dedup2 + dedup == n=1 bit-for-bit");
                    cudaFree(d_mids); cudaFree(d_iota); cudaFree(d_mgu); cudaFree(d_mdn); cudaFree(d_mact);
                    cudaFree(mga); cudaFree(mgb); cudaFree(md1); cudaFree(rga); cudaFree(rgb); cudaFree(rd1);
                }

                // 5) RAII CUDA graph capture + replay of both chunked expert_matvec_dedup2 and expert_matvec_dedup
                ck(cudaStreamSynchronize(s));
                GraphExec gx_d(instantiate_graph(capture_graph(s, [&]() {
                    wf->expert_matvec_dedup2(m, m2, dx, ya, yb, rows, d_dm, total_groups, s);
                    wf->expert_matvec_dedup(m, dx, y1, rows, d_dm, total_groups, s);
                })));
                ck(cudaMemsetAsync(ya, 0xA5, el * 2, s)); ck(cudaMemsetAsync(yb, 0xA5, el * 2, s));
                ck(cudaMemsetAsync(y1, 0xA5, el * 2, s));
                ck(cudaGraphLaunch(gx_d.get(), s));
                ck(cudaStreamSynchronize(s));
                const auto cga = down(ya, el), cgb = down(yb, el), cg1 = down(y1, el);
                check(std::memcmp(cga.data(), ra.data(), el * 2) == 0 &&
                      std::memcmp(cgb.data(), rb.data(), el * 2) == 0 &&
                      std::memcmp(cg1.data(), ra.data(), el * 2) == 0,
                      "CUDA graph capture/replay of chunked dedup2 + dedup == n=1 bit-for-bit");

                // 6) Two-stream concurrency on expert_matvec_dedup2 with DISTINCT banks and dmap slices vs single refs
                cudaStream_t s2; ck(cudaStreamCreate(&s2));
                __nv_bfloat16 * y2a = nullptr, * y2b = nullptr;
                ck(cudaMalloc(&y2a, el * 2)); ck(cudaMalloc(&y2b, el * 2));
                const int * d_dm2 = d_dm + size_t(48) * DS;
                ck(cudaMemsetAsync(ya, 0xA5, el * 2, s)); ck(cudaMemsetAsync(yb, 0xA5, el * 2, s));
                wf->expert_matvec_dedup2(m, m2, dx, ya, yb, rows, d_dm, 48, s);
                ck(cudaStreamSynchronize(s));
                const auto s1_ref_a = down(ya, el), s1_ref_b = down(yb, el);
                ck(cudaMemsetAsync(y2a, 0xA5, el * 2, s2)); ck(cudaMemsetAsync(y2b, 0xA5, el * 2, s2));
                wf->expert_matvec_dedup2(m2, m, dx, y2a, y2b, rows, d_dm2, 48, s2);
                ck(cudaStreamSynchronize(s2));
                const auto s2_ref_a = down(y2a, el), s2_ref_b = down(y2b, el);
                int dbad = 0;
                for (int round = 0; round < 50; ++round) {
                    ck(cudaMemsetAsync(ya, 0xA5, el * 2, s)); ck(cudaMemsetAsync(yb, 0xA5, el * 2, s));
                    ck(cudaMemsetAsync(y2a, 0xA5, el * 2, s2)); ck(cudaMemsetAsync(y2b, 0xA5, el * 2, s2));
                    spin_kernel<<<1, 1, 0, s>>>(static_cast<long long>(lcg() % 150000));
                    spin_kernel<<<1, 1, 0, s2>>>(static_cast<long long>(lcg() % 150000));
                    wf->expert_matvec_dedup2(m, m2, dx, ya, yb, rows, d_dm, 48, s);
                    wf->expert_matvec_dedup2(m2, m, dx, y2a, y2b, rows, d_dm2, 48, s2);
                    ck(cudaStreamSynchronize(s)); ck(cudaStreamSynchronize(s2));
                    const auto a1 = down(ya, el), b1 = down(yb, el), a2 = down(y2a, el), b2 = down(y2b, el);
                    dbad += std::memcmp(a1.data(), s1_ref_a.data(), el * 2) != 0 ||
                            std::memcmp(b1.data(), s1_ref_b.data(), el * 2) != 0 ||
                            std::memcmp(a2.data(), s2_ref_a.data(), el * 2) != 0 ||
                            std::memcmp(b2.data(), s2_ref_b.data(), el * 2) != 0;
                }
                check(dbad == 0, "expert_matvec_dedup2 on two streams (distinct inputs) matches single-stream refs");
                cudaFree(y2a); cudaFree(y2b); ck(cudaStreamDestroy(s2));
                cudaFree(dx); cudaFree(d_dm); cudaFree(ya); cudaFree(yb); cudaFree(y1); cudaFree(refa); cudaFree(refb);
                std::printf("x3_moe dedup/dedup2 %dx%d: n=8x8, n=16x8 NB=2, 160-group, fallback, graph, 2-stream OK\n",
                            rows, cols);
            }
            g = saved_g;
        }
        cudaFree(wd);
    };

    run_bank(512, 1024);   // rows: one 512-column item of the prompt lists
    // Capture a graph on the smaller 512x1024 shape (2 codecs), then run run_bank(512, 3072) + 8-codec m8 to grow
    // sc.moe_a, sc.moe_p, and sc.moe_l, then replay this graph to verify captured MoE scratch retirement (no UAF).
    std::unique_ptr<GraphExec> grow_graph;
    __half * gg_x = nullptr; int * gg_dm = nullptr; __nv_bfloat16 * gg_y = nullptr;
    std::vector<__nv_bfloat16> gg_ref;
    {
        const uint32_t saved_g = g;
        g = 0x910F4A1u;
        const int gr_r = 512, gr_c = 1024;
        std::vector<char> raw_g;
        for (int e = 0; e < 2; ++e) {
            const X3Record rec = x3_record_make(gr_r, gr_c, 32, X3_CODEC_MUL1);
            raw_g.insert(raw_g.end(), reinterpret_cast<const char *>(&rec), reinterpret_cast<const char *>(&rec) + sizeof rec);
            for (size_t i = 0; i < size_t(gr_r / 16) * (gr_c / 16) * 32u; ++i) {
                const uint16_t w = uint16_t(lcg() >> 16);
                raw_g.insert(raw_g.end(), reinterpret_cast<const char *>(&w), reinterpret_cast<const char *>(&w) + 2);
            }
            for (int i = 0; i < gr_c + gr_r; ++i) {
                const __half h = __float2half(0.5f + std::fabs(rnd()));
                raw_g.insert(raw_g.end(), reinterpret_cast<const char *>(&h), reinterpret_cast<const char *>(&h) + 2);
            }
        }
        const Mat mg = wf->load(raw_g, gr_r * 2, gr_c, upload, s);
        std::vector<__half> hx(size_t(2) * gr_c);
        for (auto & v : hx) v = __float2half(rnd());
        std::vector<int> hdm(size_t(2) * x3::XW_DMAP_STRIDE, 0);
        hdm[0] = 0; hdm[1] = 2; hdm[2] = 0; hdm[3] = 1; hdm[2 + x3::XW_DMAP_COLS] = 0; hdm[3 + x3::XW_DMAP_COLS] = 1;
        hdm[x3::XW_DMAP_STRIDE + 0] = 1; hdm[x3::XW_DMAP_STRIDE + 1] = 1;
        hdm[x3::XW_DMAP_STRIDE + 2] = 1; hdm[x3::XW_DMAP_STRIDE + 2 + x3::XW_DMAP_COLS] = 2;
        gg_x = up(hx); gg_dm = up(hdm);
        ck(cudaMalloc(&gg_y, size_t(3) * gr_r * 2));
        ck(cudaMemsetAsync(gg_y, 0xA5, size_t(3) * gr_r * 2, s));
        wf->expert_matvec_dedup(mg, gg_x, gg_y, gr_r, gg_dm, 2, s);
        ck(cudaStreamSynchronize(s));
        gg_ref = down(gg_y, size_t(3) * gr_r);
        grow_graph = std::make_unique<GraphExec>(instantiate_graph(capture_graph(s, [&]() {
            wf->expert_matvec_dedup(mg, gg_x, gg_y, gr_r, gg_dm, 2, s);
        })));
        g = saved_g;
    }
    run_bank(512, 3072);   // 192 k slices: grows sc.moe_a and sc.moe_p after grow_graph capture

    {   // The 9 wide-pmoe codecs KH in {3,4,5,6,7,8,10,12,16}: bitwise parity between wide pmoe (count=65 -> 64 wide +
        // 1 narrow) and narrow pmoe (32 + 32 + 1), plus 18 consecutive large-list uploads wrapping the 16-slot pinned ring.
        const int kh_all[9] = {3, 4, 5, 6, 7, 8, 10, 12, 16};
        const int rows = 512, cols = 1024, kExp = 9, cap = 65;
        std::vector<char> raw8;
        for (int e = 0; e < kExp; ++e) {
            const uint32_t words = uint32_t(8 * kh_all[e]);
            const X3Record rec = x3_record_make(rows, cols, words, X3_CODEC_MUL1);
            raw8.insert(raw8.end(), reinterpret_cast<const char *>(&rec), reinterpret_cast<const char *>(&rec) + sizeof rec);
            for (size_t i = 0; i < size_t(rows / 16) * (cols / 16) * words; ++i) {
                const uint16_t w = uint16_t(lcg() >> 16);
                raw8.insert(raw8.end(), reinterpret_cast<const char *>(&w), reinterpret_cast<const char *>(&w) + 2);
            }
            for (int i = 0; i < cols + rows; ++i) {
                const __half h = __float2half(0.5f + std::fabs(rnd()));
                raw8.insert(raw8.end(), reinterpret_cast<const char *>(&h), reinterpret_cast<const char *>(&h) + 2);
            }
        }
        const Mat m8 = wf->load(raw8, rows * kExp, cols, upload, s);
        const int total_a = kExp * cap;
        std::vector<__half> x8(size_t(total_a) * cols);
        for (auto & v : x8) v = __float2half(rnd());
        std::vector<int> cnt_wide(kExp, cap), grp_wide(size_t(kExp) * cap, -1);
        std::vector<int> cnt_a(kExp, 32), cnt_b(kExp, 32), cnt_c(kExp, 1);
        std::vector<int> grp_a(size_t(kExp) * 32), grp_b(size_t(kExp) * 32), grp_c(kExp);
        for (int e = 0; e < kExp; ++e) {
            for (int i = 0; i < cap; ++i) grp_wide[size_t(e) * cap + i] = e * cap + i;
            for (int i = 0; i < 32; ++i) {
                grp_a[size_t(e) * 32 + i] = e * cap + i;
                grp_b[size_t(e) * 32 + i] = e * cap + 32 + i;
            }
            grp_c[size_t(e)] = e * cap + 64;
        }
        __half * dx8 = up(x8);
        int * dgw = up(grp_wide), * dga = up(grp_a), * dgb = up(grp_b), * dgc = up(grp_c);
        __nv_bfloat16 * dy_narrow = nullptr, * dy_wide = nullptr;
        ck(cudaMalloc(&dy_narrow, size_t(total_a) * rows * 2));
        ck(cudaMalloc(&dy_wide, size_t(total_a) * rows * 2));
        ck(cudaMemsetAsync(dy_narrow, 0xA5, size_t(total_a) * rows * 2, s));
        check(wf->expert_gemm_with_host_counts(m8, dx8, dy_narrow, rows, nullptr, cnt_a.data(), dga, 32, kExp, 1, true, s),
              "all codecs narrow pass a");
        check(wf->expert_gemm_with_host_counts(m8, dx8, dy_narrow, rows, nullptr, cnt_b.data(), dgb, 32, kExp, 1, true, s),
              "all codecs narrow pass b");
        check(wf->expert_gemm_with_host_counts(m8, dx8, dy_narrow, rows, nullptr, cnt_c.data(), dgc, 1, kExp, 1, true, s),
              "all codecs narrow pass c");
        ck(cudaStreamSynchronize(s));
        const auto ref_narrow = down(dy_narrow, size_t(total_a) * rows);
        int ring_diff = 0;
        double ring_max_rel = 0.0;
        for (int round = 0; round < 18; ++round) {  // 16 lists/call (~80 KiB > 32 KiB) wraps 16-slot pinned ring
            ck(cudaMemsetAsync(dy_wide, 0x5A, size_t(total_a) * rows * 2, s));
            check(wf->expert_gemm_with_host_counts(m8, dx8, dy_wide, rows, nullptr, cnt_wide.data(), dgw, cap, kExp, 1, true, s),
                  "all codecs wide+narrow pass");
            if (round == 0 || round == 17) {
                ck(cudaStreamSynchronize(s));
                const auto got_wide = down(dy_wide, size_t(total_a) * rows);
                if (std::memcmp(got_wide.data(), ref_narrow.data(), ref_narrow.size() * 2) != 0) ++ring_diff;
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < ref_narrow.size(); ++i) {
                    const double a = __bfloat162float(ref_narrow[i]), b = __bfloat162float(got_wide[i]);
                    num += (a - b) * (a - b);
                    den += a * a;
                }
                ring_max_rel = std::max(ring_max_rel, std::sqrt(num / std::max(den, 1e-12)));
            }
        }
        ck(cudaStreamSynchronize(s));
        std::printf("x3_moe all codecs KH={3,4,5,6,7,8,10,12,16} wide==narrow bitwise + 18-round ring wrap: %d diffs (rel=%.2e)\n",
                    ring_diff, ring_max_rel);
        if (wf->has_matvec_ld()) {
            check(ring_diff == 0, "all-8 wide codecs bitwise equal to narrow pmoe across pinned ring wrap");
        } else {
            check(ring_max_rel < 1e-3, "all-8 wide codecs close to narrow cuBLAS fallback under x3v");
        }
        // Replay grow_graph AFTER run_bank(512, 3072) grew sc.moe_a/sc.moe_p and m8 (8 codecs) grew sc.moe_l:
        // retired MoE scratch must keep the earlier graph valid and bit-identical.
        ck(cudaMemsetAsync(gg_y, 0xA5, gg_ref.size() * 2, s));
        ck(cudaGraphLaunch(grow_graph->get(), s));
        ck(cudaStreamSynchronize(s));
        const auto gg_got = down(gg_y, gg_ref.size());
        check(std::memcmp(gg_got.data(), gg_ref.data(), gg_ref.size() * 2) == 0,
              "captured dedup graph replays bit-identically after subsequent sc.moe_{a,p,l} growth");
        grow_graph.reset();
        cudaFree(gg_x); cudaFree(gg_dm); cudaFree(gg_y);
        cudaFree(dx8); cudaFree(dgw); cudaFree(dga); cudaFree(dgb); cudaFree(dgc);
        cudaFree(dy_narrow); cudaFree(dy_wide);
    }

    {   // Non-512-multiple rows (rows % 128 == 0 && rows % 512 != 0, e.g. DS41 F=2304): covers single-group
        // rows={128,256,384} and multi-group partial-512 tails {640,768,896} at cols=3072 (kparts=2 > 1),
        // both per_slot_input=true (topk=1) and per_slot_input=false (topk=8, DS41 gate/up), with partial-wide
        // counts (48, 52) and multi-part same-codec wide lists (L.count=3). Checks accuracy vs expert_matvec,
        // bitwise wide+narrow == narrow-only pmoe (when window enabled), and leading+trailing OOB sentinels.
        const int cols = 3072;
        const int Kp[E] = {2, 3, 2, 2, 2, 3};  // e=2(48), e=3(52), e=4(64) share K2 -> multi-part wide list
        const int bcnt[E] = {1, 16, 48, 52, 64, 75};
        const int cap_b = 75;
        int total_a = 0;
        for (int e = 0; e < E; ++e) total_a += bcnt[e];  // 256 == 32 * 8
        std::vector<int> counts(bcnt, bcnt + E), groups(size_t(E) * cap_b, -1), ids_b(size_t(total_a), 0);
        int cur_a = 0;
        for (int e = 0; e < E; ++e) {
            for (int i = 0; i < bcnt[e]; ++i) {
                groups[size_t(e) * cap_b + i] = cur_a;
                ids_b[size_t(cur_a)] = e;
                ++cur_a;
            }
        }
        // Split bcnt into 3 narrow-only chunks (<= 32 per expert) for bitwise wide+narrow vs narrow-only pmoe check.
        std::array<std::vector<int>, 3> n_counts, n_groups;
        std::array<int *, 3> d_ng{};
        for (int pass = 0; pass < 3; ++pass) {
            n_counts[size_t(pass)].assign(E, 0);
            n_groups[size_t(pass)].assign(size_t(E) * 32, -1);
            const int off = pass * 32;
            for (int e = 0; e < E; ++e) {
                const int c = std::max(0, std::min(32, bcnt[e] - off));
                n_counts[size_t(pass)][size_t(e)] = c;
                for (int i = 0; i < c; ++i)
                    n_groups[size_t(pass)][size_t(e) * 32 + i] = groups[size_t(e) * cap_b + off + i];
            }
            d_ng[size_t(pass)] = up(n_groups[size_t(pass)]);
        }
        int * dgb = up(groups), * dib = up(ids_b);
        std::vector<__half> xb(size_t(total_a) * cols);
        for (auto & v : xb) v = __float2half(rnd());
        __half * dxb = up(xb);
        const size_t pad_el = 512;
        auto bf16_guard_ok = [&](const std::vector<__nv_bfloat16> & buf, size_t start, size_t cnt) {
            for (size_t i = 0; i < cnt; ++i) {
                uint16_t v = 0;
                std::memcpy(&v, &buf[start + i], 2);
                if (v != 0xA5A5u) return false;
            }
            return true;
        };
        auto bf16_rel_rms = [&](const std::vector<__nv_bfloat16> & a, const std::vector<__nv_bfloat16> & b,
                                size_t off_b, size_t n_el) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < n_el; ++i) {
                const double va = __bfloat162float(a[i]);
                const double vb = __bfloat162float(b[off_b + i]);
                const double d = va - vb;
                num += d * d;
                den += va * va;
            }
            return std::sqrt(num / std::max(den, 1e-12));
        };
        for (int rows : {128, 256, 384, 640, 768, 896}) {
            std::vector<char> raw_p;
            for (int e = 0; e < E; ++e) {
                const uint32_t words = 16u * uint32_t(Kp[e]);
                const X3Record rec = x3_record_make(uint32_t(rows), uint32_t(cols), words, X3_CODEC_MUL1);
                raw_p.insert(raw_p.end(), reinterpret_cast<const char *>(&rec),
                             reinterpret_cast<const char *>(&rec) + sizeof rec);
                for (size_t i = 0; i < size_t(rows / 16) * (cols / 16) * words; ++i) {
                    const uint16_t w = uint16_t(lcg() >> 16);
                    raw_p.insert(raw_p.end(), reinterpret_cast<const char *>(&w),
                                 reinterpret_cast<const char *>(&w) + 2);
                }
                for (int i = 0; i < cols + rows; ++i) {
                    const __half h = __float2half(0.5f + std::fabs(rnd()));
                    raw_p.insert(raw_p.end(), reinterpret_cast<const char *>(&h),
                                 reinterpret_cast<const char *>(&h) + 2);
                }
            }
            const Mat mp = wf->load(raw_p, rows * E, cols, upload, s);
            const size_t out_el = size_t(total_a) * size_t(rows);
            __nv_bfloat16 * dy_ref = nullptr, * dy_b = nullptr, * dy_nar = nullptr;
            ck(cudaMalloc(&dy_ref, out_el * 2));
            ck(cudaMalloc(&dy_b, (out_el + 2 * pad_el) * 2));
            ck(cudaMalloc(&dy_nar, out_el * 2));

            // Exercise both per_slot_input=true (topk=1) and per_slot_input=false (topk=8, DS41 gate/up).
            for (int mode = 0; mode < 2; ++mode) {
                const bool per_slot = (mode == 0);
                const int topk_m = per_slot ? 1 : 8;
                const int ntok_m = total_a / topk_m;
                ck(cudaMemsetAsync(dy_b, 0xA5, (out_el + 2 * pad_el) * 2, s));
                for (int t = 0; t < ntok_m; ++t) {
                    wf->expert_matvec(mp, dxb + size_t(t) * cols, dy_ref + size_t(t) * topk_m * rows,
                                      rows, dib + t * topk_m, 1, topk_m, per_slot, s);
                }
                check(wf->expert_gemm_with_host_counts(mp, dxb, dy_b + pad_el, rows, nullptr, counts.data(), dgb,
                                                       cap_b, E, topk_m, per_slot, s),
                      "partial-512 pmoe/pmoe_wide rows=" + std::to_string(rows) + " per_slot=" + std::to_string(per_slot));
                bool nar_exact = true;
                if (wf->has_matvec_ld()) {
                    ck(cudaMemsetAsync(dy_nar, 0xA5, out_el * 2, s));
                    for (int pass = 0; pass < 3; ++pass) {
                        check(wf->expert_gemm_with_host_counts(mp, dxb, dy_nar, rows, nullptr,
                                                               n_counts[size_t(pass)].data(), d_ng[size_t(pass)],
                                                               32, E, topk_m, per_slot, s),
                              "partial-512 narrow-only rows=" + std::to_string(rows));
                    }
                }
                ck(cudaStreamSynchronize(s));
                const auto r_ref = down(dy_ref, out_el);
                const auto r_got = down(dy_b, out_el + 2 * pad_el);
                const double rel = bf16_rel_rms(r_ref, r_got, pad_el, out_el);
                const double tol = wf->has_matvec_ld() ? 1e-4 : 3e-3;
                const bool guard_ok = bf16_guard_ok(r_got, 0, pad_el) && bf16_guard_ok(r_got, pad_el + out_el, pad_el);
                if (wf->has_matvec_ld()) {
                    const auto r_nar = down(dy_nar, out_el);
                    nar_exact = std::memcmp(r_nar.data(), r_got.data() + pad_el, out_el * 2) == 0;
                    check(nar_exact, "partial-512 rows=" + std::to_string(rows) +
                                     " per_slot=" + std::to_string(per_slot) + " wide+narrow bitwise == narrow-only");
                }
                if (per_slot) {
                    std::printf("x3_moe partial-512 rows=%d (mod512=%d, cols=%d, kp=2): rel=%.2e wide==nar=%s guard=%s\n",
                                rows, rows % 512, cols, rel, wf->has_matvec_ld() ? (nar_exact ? "OK" : "DIFF") : "skip",
                                guard_ok ? "OK" : "OVERWRITE");
                }
                check(rel < tol, "partial-512 rows=" + std::to_string(rows) +
                                 " per_slot=" + std::to_string(per_slot) + " rel_rms vs expert_matvec");
                check(guard_ok, "partial-512 rows=" + std::to_string(rows) +
                                " per_slot=" + std::to_string(per_slot) + " no leading/trailing OOB write");
            }
            cudaFree(dy_ref); cudaFree(dy_b); cudaFree(dy_nar);
        }
        for (int pass = 0; pass < 3; ++pass) cudaFree(d_ng[size_t(pass)]);
        cudaFree(dxb); cudaFree(dgb); cudaFree(dib);
    }

    {   // The widths a caller names find their codec, 8 bits included: a miss reads every slot's header back from the card.
        x3::XwBank b; b.codec_of[16] = 3; b.codec_of[4] = 1;
        check(b.codec_at(16) == 3 && b.codec_at(4) == 1 && b.codec_at(17) == x3::XwBank::XW_NO_CODEC && b.codec_at(255) == x3::XwBank::XW_NO_CODEC, "codec of a named width");
    }
    {   // Pure rule checks for narrow16 -> wide64 tail promotion (window.hpp).
        check(!x3::xw_pmoe_promote_narrow_tails(0, 0, 8, 36, 82), "tail_promote: zero tails");
        check(!x3::xw_pmoe_promote_narrow_tails(1, 0, 0, 36, 82), "tail_promote: zero w64_lim");
        check(!x3::xw_pmoe_promote_narrow_tails(1, 0, 8, 0, 82), "tail_promote: zero w64_items");
        check(!x3::xw_pmoe_promote_narrow_tails(1, 0, 8, 36, 0), "tail_promote: zero dev_sms");
        // DS41 GU (36 items/part) on 82 SMs: 1..2 tails fit in 1 wave; 3 standalone does not; 1 open + 3 tails fits in 2 waves.
        check(x3::xw_pmoe_promote_narrow_tails(1, 0, 8, 36, 82), "tail_promote: DS41 GU 1 tail");
        check(x3::xw_pmoe_promote_narrow_tails(2, 0, 8, 36, 82), "tail_promote: DS41 GU 2 tails");
        check(!x3::xw_pmoe_promote_narrow_tails(3, 0, 8, 36, 82), "tail_promote: DS41 GU 3 standalone tails stay narrow");
        check(x3::xw_pmoe_promote_narrow_tails(3, 1, 8, 36, 82), "tail_promote: DS41 GU 1 open + 3 tails merge");
        check(!x3::xw_pmoe_promote_narrow_tails(4, 1, 8, 36, 82), "tail_promote: DS41 GU 1 open + 4 tails > 2 waves");
        // NemoChonk UP (56 items/part) on 82 SMs: 1 standalone or 1 open + 1 tail; 2 standalone stays narrow.
        check(x3::xw_pmoe_promote_narrow_tails(1, 0, 8, 56, 82), "tail_promote: NemoChonk UP 1 tail");
        check(!x3::xw_pmoe_promote_narrow_tails(2, 0, 8, 56, 82), "tail_promote: NemoChonk UP 2 standalone stay narrow");
        check(x3::xw_pmoe_promote_narrow_tails(1, 1, 8, 56, 82), "tail_promote: NemoChonk UP 1 open + 1 tail merge");
        // Respects w64_lim and avoids signed overflow on huge inputs.
        check(!x3::xw_pmoe_promote_narrow_tails(9, 0, 8, 8, 170), "tail_promote: exceeds w64_lim");
        check(!x3::xw_pmoe_promote_narrow_tails(INT_MAX, 1, 8, 36, 82), "tail_promote: INT_MAX overflow safe");

        // Live GPU bitwise check: (XW_PMOE_MAX_PARTS + 1) same-codec experts at c=13 (tail_cnt > w64_lim => stays
        // unpromoted narrow16 on both <128-SM and >=128-SM cards, exercising L.n<=XW_MAX_N zero-fill in
        // xw_pmoe_had_in) must match per-expert promoted wide64 (tail_cnt=1 => promoted to wide64, exercising
        // L.n>XW_MAX_N skip-zero-fill) bit for bit.
        const int E10 = x3::XW_PMOE_MAX_PARTS + 1, c10 = 13, r10 = 512, k10 = 1024;
        std::vector<char> raw10;
        for (int e = 0; e < E10; ++e) {
            const X3Record rec = x3_record_make(r10, k10, 48u, X3_CODEC_MUL1);
            raw10.insert(raw10.end(), reinterpret_cast<const char *>(&rec),
                         reinterpret_cast<const char *>(&rec) + sizeof rec);
            for (size_t i = 0; i < size_t(r10 / 16) * size_t(k10 / 16) * 48u; ++i) {
                const uint16_t w = uint16_t(lcg() >> 16);
                raw10.insert(raw10.end(), reinterpret_cast<const char *>(&w), reinterpret_cast<const char *>(&w) + 2);
            }
            for (int i = 0; i < k10 + r10; ++i) {
                const __half h = __float2half(0.5f + std::fabs(rnd()));
                raw10.insert(raw10.end(), reinterpret_cast<const char *>(&h), reinterpret_cast<const char *>(&h) + 2);
            }
        }
        const Mat m10 = wf->load(raw10, r10 * E10, k10, upload, s);
        const int tot10 = E10 * c10;
        std::vector<__half> hx10(size_t(tot10) * k10);
        for (auto & v : hx10) v = __float2half(rnd());
        std::vector<int> cnt10(E10, c10);
        std::vector<int> grp10(size_t(tot10), 0);
        for (int i = 0; i < tot10; ++i) grp10[size_t(i)] = i;
        __half * dx10 = up(hx10);
        int * dg10 = up(grp10);
        __nv_bfloat16 * dy_unprom = nullptr, * dy_prom = nullptr;
        ck(cudaMalloc(&dy_unprom, size_t(tot10) * r10 * 2));
        ck(cudaMalloc(&dy_prom, size_t(tot10) * r10 * 2));
        ck(cudaMemsetAsync(dy_unprom, 0xA5, size_t(tot10) * r10 * 2, s));
        ck(cudaMemsetAsync(dy_prom, 0xA5, size_t(tot10) * r10 * 2, s));
        check(wf->expert_gemm_with_host_counts(m10, dx10, dy_unprom, r10, nullptr, cnt10.data(), dg10, c10, E10, 1,
                                               true, s),
              "tail_promote: (MAX_PARTS+1)-expert unpromoted narrow16 pass");
        for (int e = 0; e < E10; ++e) {
            std::vector<int> one_cnt(E10, 0);
            one_cnt[size_t(e)] = c10;
            check(wf->expert_gemm_with_host_counts(m10, dx10, dy_prom, r10, nullptr, one_cnt.data(), dg10, c10, E10, 1,
                                                   true, s),
                  "tail_promote: 1-expert promoted wide64 pass");
        }
        ck(cudaStreamSynchronize(s));
        const auto h_unprom = down(dy_unprom, size_t(tot10) * r10);
        const auto h_prom = down(dy_prom, size_t(tot10) * r10);
        if (wf->has_matvec_ld()) {
            check(std::memcmp(h_unprom.data(), h_prom.data(), size_t(tot10) * r10 * 2) == 0,
                  "tail_promote: unpromoted narrow16 == promoted wide64 bitwise (c=13)");
        }
        cudaFree(dy_unprom); cudaFree(dy_prom); cudaFree(dx10); cudaFree(dg10);
    }

    {   // Extra-wide pmoe_wide128 (BN = 128, K_TILE = 4) + wide64 (BN = 64, K_TILE = 8) + narrow (N = 16)
        // across ALL 9 Mul1 codecs KH in {2,3,4,5,6,7,8,10,12} (every codec hits wide128 >= 81; 161 hits
        // wide128 + wide64(33); 96/97 hit wave-2 end and wave-3 1-token start; 193 hits wide128+wide64+narrow),
        // covering:
        //   - cols = 128  (kp=1, k_slices=8: single K_TILE for BN=64 + fused H128),
        //   - cols = 1024 (kp=1, k_slices=64: fused H128 for both per_slot_input=true and false, topk=8),
        //   - cols = 2688 (kp=2, k_slices=84: partial K_TILE=8 tail),
        //   - cols = 5248 (kp=4, k_slices=82: partial K_TILE=4 and K_TILE=8 tails),
        //   - cols = 10368 (kp=8, k_slices=81: odd k_slices exercising has_p1==false at rows=256).
        const int kh_all[10] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 16};
        const int cnt_128[10] = {96, 81, 161, 97, 127, 128, 129, 193, 256, 225};
        const int kExp = 10, cap = 256;
        int total_a = 0;
        for (int e = 0; e < kExp; ++e) total_a += cnt_128[e];
        std::vector<int> h_cnt(cnt_128, cnt_128 + kExp), h_grp(size_t(kExp) * cap, -1);
        int cur_a = 0;
        for (int e = 0; e < kExp; ++e)
            for (int i = 0; i < cnt_128[e]; ++i) h_grp[size_t(e) * cap + i] = cur_a++;
        // Split into 8 narrow-only passes (<= 32/expert) for bitwise wide128+wide64+narrow == narrow-only check.
        constexpr int kNarPasses = 8;
        std::array<std::vector<int>, kNarPasses> n_cnt, n_grp;
        std::array<int *, kNarPasses> d_ng{};
        for (int p = 0; p < kNarPasses; ++p) {
            n_cnt[size_t(p)].assign(kExp, 0);
            n_grp[size_t(p)].assign(size_t(kExp) * 32, -1);
            for (int e = 0; e < kExp; ++e) {
                const int c = std::max(0, std::min(32, cnt_128[e] - p * 32));
                n_cnt[size_t(p)][size_t(e)] = c;
                for (int i = 0; i < c; ++i) n_grp[size_t(p)][size_t(e) * 32 + i] = h_grp[size_t(e) * cap + p * 32 + i];
            }
            d_ng[size_t(p)] = up(n_grp[size_t(p)]);
        }
        int * dgw = up(h_grp);
        const size_t pad_el = 512;
        auto guard_ok_128 = [&](const std::vector<__nv_bfloat16> & buf, size_t start, size_t cnt) {
            for (size_t i = 0; i < cnt; ++i) {
                uint16_t v = 0;
                std::memcpy(&v, &buf[start + i], 2);
                if (v != 0xA5A5u) return false;
            }
            return true;
        };
        struct WideCase { int rows, cols, topk; bool per_slot; };
        const WideCase cases[] = {
            {640, 128,   1, true},
            {640, 1024,  1, true},
            {640, 1024,  8, false},
            {640, 2688,  1, true},
            {640, 5248,  1, true},
            {256, 10368, 1, true},
        };
        for (const auto & tc : cases) {
            const int rows = tc.rows, cols = tc.cols;
            const size_t out_el = size_t(total_a) * size_t(rows);
            std::vector<char> raw9;
            for (int e = 0; e < kExp; ++e) {
                const uint32_t words = uint32_t(8 * kh_all[e]);
                const X3Record rec = x3_record_make(uint32_t(rows), uint32_t(cols), words, X3_CODEC_MUL1);
                raw9.insert(raw9.end(), reinterpret_cast<const char *>(&rec),
                            reinterpret_cast<const char *>(&rec) + sizeof rec);
                for (size_t i = 0; i < size_t(rows / 16) * size_t(cols / 16) * words; ++i) {
                    const uint16_t w = uint16_t(lcg() >> 16);
                    raw9.insert(raw9.end(), reinterpret_cast<const char *>(&w),
                                reinterpret_cast<const char *>(&w) + 2);
                }
                for (int i = 0; i < cols + rows; ++i) {
                    const __half h = __float2half(0.5f + std::fabs(rnd()));
                    raw9.insert(raw9.end(), reinterpret_cast<const char *>(&h),
                                reinterpret_cast<const char *>(&h) + 2);
                }
            }
            const Mat m9 = wf->load(raw9, rows * kExp, cols, upload, s);
            check(wf->has_native_expert_gemm(m9, rows) == wf->has_matvec_ld(),
                  "has_native_expert_gemm tracks window availability for X3 banks");
            const size_t x_rows = tc.per_slot ? size_t(total_a) : size_t((total_a + tc.topk - 1) / tc.topk);
            std::vector<__half> hx(x_rows * size_t(cols));
            for (auto & v : hx) v = __float2half(rnd());
            __half * dx = up(hx);
            __nv_bfloat16 * dy_nar = nullptr, * dy_w128 = nullptr;
            ck(cudaMalloc(&dy_nar, out_el * 2));
            ck(cudaMalloc(&dy_w128, (out_el + 2 * pad_el) * 2));
            ck(cudaMemsetAsync(dy_nar, 0xA5, out_el * 2, s));
            ck(cudaMemsetAsync(dy_w128, 0xA5, (out_el + 2 * pad_el) * 2, s));
            for (int p = 0; p < kNarPasses; ++p) {
                check(wf->expert_gemm_with_host_counts(m9, dx, dy_nar, rows, nullptr, n_cnt[size_t(p)].data(),
                                                       d_ng[size_t(p)], 32, kExp, tc.topk, tc.per_slot, s),
                      "wide128 ref narrow pass cols=" + std::to_string(cols));
            }
            check(wf->expert_gemm_with_host_counts(m9, dx, dy_w128 + pad_el, rows, nullptr, h_cnt.data(), dgw,
                                                   cap, kExp, tc.topk, tc.per_slot, s),
                  "wide128+wide64+narrow pass cols=" + std::to_string(cols));
            ck(cudaStreamSynchronize(s));
            const auto r_nar = down(dy_nar, out_el);
            const auto r_got = down(dy_w128, out_el + 2 * pad_el);
            const bool ok_guard = guard_ok_128(r_got, 0, pad_el) && guard_ok_128(r_got, pad_el + out_el, pad_el);
            double num = 0.0, den = 0.0;
            size_t bdiffs = 0;
            for (size_t i = 0; i < out_el; ++i) {
                uint16_t a = 0, b = 0;
                std::memcpy(&a, &r_nar[i], 2);
                std::memcpy(&b, &r_got[pad_el + i], 2);
                if (a != b) ++bdiffs;
                const double fa = __bfloat162float(r_nar[i]), fb = __bfloat162float(r_got[pad_el + i]);
                num += (fa - fb) * (fa - fb);
                den += fa * fa;
            }
            const double rel = std::sqrt(num / std::max(den, 1e-12));
            std::printf("x3_moe wide128 all-9 codecs rows=%d cols=%d per_slot=%d: bit_diffs=%zu rel=%.2e guard=%s\n",
                        rows, cols, tc.per_slot ? 1 : 0, bdiffs, rel, ok_guard ? "OK" : "OVERWRITE");
            if (wf->has_matvec_ld()) {
                check(bdiffs == 0, "wide128 all-9 codecs bitwise == narrow pmoe cols=" + std::to_string(cols));
            } else {
                check(rel < 1e-3, "wide128 fallback close to narrow under x3v cols=" + std::to_string(cols));
            }
            check(ok_guard, "wide128 no leading/trailing OOB write cols=" + std::to_string(cols));
            cudaFree(dx); cudaFree(dy_nar); cudaFree(dy_w128);
        }
        for (int p = 0; p < kNarPasses; ++p) cudaFree(d_ng[size_t(p)]);
        cudaFree(dgw);
    }

    {   // Fused dense pair_matvec_f32 (equal & asymmetric rows, cols=5120 kparts>1) and grouped_slices_matvec_f32
        // (groups = 4, 8, and 12 crossing XW_MAX_PARTS = 8, cols=2048 kparts>1): bitwise identity vs per-matrix
        // matvec_f32 across NB=1 and NB=2 (n=1..16), leading+trailing OOB sentinels, poisoned-output rejection
        // checks, unwarmed capture decline + retired-scratch UAF safety, and cold NB=2 graph capture/replay.
        auto make_dense_x3 = [&](int rows, int cols, int kh) -> Mat {
            const uint32_t words = uint32_t(8 * kh);
            const X3Record rec = x3_record_make(uint32_t(rows), uint32_t(cols), words, X3_CODEC_MUL1);
            std::vector<char> raw;
            raw.insert(raw.end(), reinterpret_cast<const char *>(&rec),
                       reinterpret_cast<const char *>(&rec) + sizeof rec);
            for (size_t i = 0; i < size_t(rows / 16) * size_t(cols / 16) * words; ++i) {
                const uint16_t w = uint16_t(lcg() >> 16);
                raw.insert(raw.end(), reinterpret_cast<const char *>(&w), reinterpret_cast<const char *>(&w) + 2);
            }
            for (int i = 0; i < cols + rows; ++i) {
                const __half h = __float2half(0.5f + std::fabs(rnd()));
                raw.insert(raw.end(), reinterpret_cast<const char *>(&h), reinterpret_cast<const char *>(&h) + 2);
            }
            return wf->load(raw, rows, cols, upload, s);
        };
        const uint32_t kGuardU32 = 0x5A5A5A5Au;
        auto guard_intact = [&](const std::vector<float> & buf, size_t start, size_t count) {
            for (size_t i = 0; i < count; ++i) {
                uint32_t bits = 0;
                std::memcpy(&bits, &buf[start + i], 4);
                if (bits != kGuardU32) return false;
            }
            return true;
        };
        const size_t pad_f = 128;

        // 1) Cold-capture / unwarmed decline / retired-scratch UAF regression on a fresh large pair (3072+3072 x 5120,
        //    strictly larger than any prior single-matrix sc.win_cap).
        if (wf->has_matvec_ld()) {
            const int big_r = 3072, big_c = 5120;
            const Mat big_a = make_dense_x3(big_r, big_c, 6);
            const Mat big_b = make_dense_x3(big_r, big_c, 6);
            std::vector<__half> hx_big(size_t(16) * big_c);
            for (auto & v : hx_big) v = __float2half(rnd());
            __half * dx_big = up(hx_big);
            float * dya_ref = nullptr, * dyb_ref = nullptr, * dya = nullptr, * dyb = nullptr;
            ck(cudaMalloc(&dya_ref, size_t(16) * big_r * sizeof(float)));
            ck(cudaMalloc(&dyb_ref, size_t(16) * big_r * sizeof(float)));
            ck(cudaMalloc(&dya, (size_t(16) * big_r + 2 * pad_f) * sizeof(float)));
            ck(cudaMalloc(&dyb, (size_t(16) * big_r + 2 * pad_f) * sizeof(float)));

            // Before warm_pair_matvec: capture sees need > sc.win_cap -> returns false cleanly and lets fallback
            // capture bake the smaller sc.win pointer into ge_fallback.
            bool declined_in_capture = false;
            ck(cudaStreamSynchronize(s));
            cudaGraph_t cg_fb = capture_graph(s, [&]() {
                declined_in_capture = !wf->pair_matvec_f32(big_a, big_b, dx_big, dya + pad_f, dyb + pad_f, 5, s);
                if (declined_in_capture) {
                    wf->matvec_f32(big_a, dx_big, dya + pad_f, 5, s);
                    wf->matvec_f32(big_b, dx_big, dyb + pad_f, 5, s);
                }
            });
            check(declined_in_capture, "pair_matvec_f32 declines cleanly inside capture when unwarmed");
            GraphExec ge_fb(instantiate_graph(cg_fb));

            // Now warm_pair_matvec grows sc.win (retiring the captured address safely), then cold-capture NB=2 (n=16)
            // with ZERO prior eager pair_matvec_f32 calls.
            wf->warm_pair_matvec(big_a, big_b);
            cudaGraph_t cg_cold = capture_graph(s, [&]() {
                check(wf->pair_matvec_f32(big_a, big_b, dx_big, dya + pad_f, dyb + pad_f, 16, s),
                      "pair_matvec_f32 cold NB=2 capture immediately after warm_pair_matvec");
            });
            GraphExec ge_cold(instantiate_graph(cg_cold));

            // Replay BOTH the new cold NB=2 pair graph AND the older fallback graph on fresh inputs (verifies no UAF).
            for (int which = 0; which < 2; ++which) {
                const int gn = (which == 0) ? 16 : 5;
                const size_t n_el = size_t(gn) * big_r;
                for (auto & v : hx_big) v = __float2half(rnd());
                ck(cudaMemcpyAsync(dx_big, hx_big.data(), size_t(gn) * big_c * sizeof(__half), cudaMemcpyHostToDevice, s));
                ck(cudaMemsetAsync(dya, 0x5A, (n_el + 2 * pad_f) * sizeof(float), s));
                ck(cudaMemsetAsync(dyb, 0x5A, (n_el + 2 * pad_f) * sizeof(float), s));
                ck(cudaGraphLaunch(which == 0 ? ge_cold.get() : ge_fb.get(), s));
                wf->matvec_f32(big_a, dx_big, dya_ref, gn, s);
                wf->matvec_f32(big_b, dx_big, dyb_ref, gn, s);
                ck(cudaStreamSynchronize(s));
                const auto ra = down(dya_ref, n_el), rb = down(dyb_ref, n_el);
                const auto ga = down(dya, n_el + 2 * pad_f), gb = down(dyb, n_el + 2 * pad_f);
                check(std::memcmp(ra.data(), ga.data() + pad_f, n_el * sizeof(float)) == 0 &&
                      std::memcmp(rb.data(), gb.data() + pad_f, n_el * sizeof(float)) == 0,
                      which == 0 ? "pair_matvec_f32 cold NB=2 replay bitwise == matvec_f32"
                                 : "pair_matvec_f32 retired-scratch fallback replay bitwise == matvec_f32");
                check(guard_intact(ga, 0, pad_f) && guard_intact(ga, pad_f + n_el, pad_f) &&
                      guard_intact(gb, 0, pad_f) && guard_intact(gb, pad_f + n_el, pad_f),
                      "pair_matvec_f32 graph replay no leading/trailing OOB write");
            }
            cudaFree(dx_big); cudaFree(dya_ref); cudaFree(dyb_ref); cudaFree(dya); cudaFree(dyb);
        }

        // 2) pair_matvec_f32 eager & negative checks at cols=5120 (kparts > 1): asymmetric (1536+640, near DS41 qa+kv)
        //    and equal rows (2304+2304, DS41 shared_gate+shared_up).
        const int p_c = 5120;
        const Mat ma = make_dense_x3(1536, p_c, 6);
        const Mat mb = make_dense_x3(640, p_c, 6);
        const Mat m_eq_a = make_dense_x3(2304, p_c, 6);
        const Mat m_eq_b = make_dense_x3(2304, p_c, 6);
        const Mat mc_diff_codec = make_dense_x3(640, p_c, 4);
        const Mat md_diff_cols = make_dense_x3(640, 512, 6);
        const Mat mk1_a = make_dense_x3(640, p_c, 2);  // KH=2 (K1.0): window_f32 == nullptr
        const Mat mk1_b = make_dense_x3(640, p_c, 2);
        wf->warm_pair_matvec(ma, mb);
        wf->warm_pair_matvec(m_eq_a, m_eq_b);

        const int max_pr = 2304;
        float * dya_ref = nullptr, * dyb_ref = nullptr, * dya = nullptr, * dyb = nullptr;
        ck(cudaMalloc(&dya_ref, size_t(16) * max_pr * sizeof(float)));
        ck(cudaMalloc(&dyb_ref, size_t(16) * max_pr * sizeof(float)));
        ck(cudaMalloc(&dya, (size_t(16) * max_pr + 2 * pad_f) * sizeof(float)));
        ck(cudaMalloc(&dyb, (size_t(16) * max_pr + 2 * pad_f) * sizeof(float)));
        std::vector<__half> hx(size_t(16) * p_c);
        for (auto & v : hx) v = __float2half(rnd());
        __half * dx = up(hx);

        // Rejected calls must return false WITHOUT touching poisoned outputs.
        const size_t chk_el = size_t(max_pr) + 2 * pad_f;
        ck(cudaMemsetAsync(dya, 0x5A, chk_el * sizeof(float), s));
        ck(cudaMemsetAsync(dyb, 0x5A, chk_el * sizeof(float), s));
        check(!wf->pair_matvec_f32(ma, mc_diff_codec, dx, dya + pad_f, dyb + pad_f, 1, s), "pair_matvec_f32 rejects mixed codecs");
        check(!wf->pair_matvec_f32(ma, md_diff_cols, dx, dya + pad_f, dyb + pad_f, 1, s), "pair_matvec_f32 rejects mismatched cols");
        check(!wf->pair_matvec_f32(mk1_a, mk1_b, dx, dya + pad_f, dyb + pad_f, 1, s), "pair_matvec_f32 rejects K1.0 (no window_f32)");
        check(!wf->pair_matvec_f32(ma, mb, dx, dya + pad_f, dyb + pad_f, 0, s), "pair_matvec_f32 rejects n=0");
        check(!wf->pair_matvec_f32(ma, mb, dx, dya + pad_f, dyb + pad_f, 17, s), "pair_matvec_f32 rejects n>max");
        check(!wf->pair_matvec_f32(ma, mb, nullptr, dya + pad_f, dyb + pad_f, 1, s), "pair_matvec_f32 rejects null x");
        check(!wf->pair_matvec_f32(ma, mb, dx, nullptr, dyb + pad_f, 1, s), "pair_matvec_f32 rejects null ya");
        check(!wf->pair_matvec_f32(ma, mb, dx, dya + pad_f, nullptr, 1, s), "pair_matvec_f32 rejects null yb");
        ck(cudaStreamSynchronize(s));
        check(guard_intact(down(dya, chk_el), 0, chk_el) && guard_intact(down(dyb, chk_el), 0, chk_el),
              "pair_matvec_f32 rejected calls leave outputs unmodified");

        if (wf->has_matvec_ld()) {
            const std::array<std::pair<Mat, Mat>, 2> pairs = {{{ma, mb}, {m_eq_a, m_eq_b}}};
            for (const auto & pr : pairs) {
                for (int n : {1, 5, 8, 12, 16}) {
                    const size_t na = size_t(n) * size_t(pr.first.rows), nb = size_t(n) * size_t(pr.second.rows);
                    ck(cudaMemsetAsync(dya, 0x5A, (na + 2 * pad_f) * sizeof(float), s));
                    ck(cudaMemsetAsync(dyb, 0x5A, (nb + 2 * pad_f) * sizeof(float), s));
                    wf->matvec_f32(pr.first, dx, dya_ref, n, s);
                    wf->matvec_f32(pr.second, dx, dyb_ref, n, s);
                    check(wf->pair_matvec_f32(pr.first, pr.second, dx, dya + pad_f, dyb + pad_f, n, s),
                          "pair_matvec_f32 launch n=" + std::to_string(n));
                    ck(cudaStreamSynchronize(s));
                    const auto ra = down(dya_ref, na), rb = down(dyb_ref, nb);
                    const auto ga = down(dya, na + 2 * pad_f), gb = down(dyb, nb + 2 * pad_f);
                    check(std::memcmp(ra.data(), ga.data() + pad_f, na * sizeof(float)) == 0 &&
                          std::memcmp(rb.data(), gb.data() + pad_f, nb * sizeof(float)) == 0,
                          "pair_matvec_f32 bitwise == matvec_f32 rows=" + std::to_string(pr.first.rows) + "+" +
                          std::to_string(pr.second.rows) + " n=" + std::to_string(n));
                    check(guard_intact(ga, 0, pad_f) && guard_intact(ga, pad_f + na, pad_f) &&
                          guard_intact(gb, 0, pad_f) && guard_intact(gb, pad_f + nb, pad_f),
                          "pair_matvec_f32 no leading/trailing OOB write n=" + std::to_string(n));
                }
            }
        } else {
            check(!wf->pair_matvec_f32(ma, mb, dx, dya + pad_f, dyb + pad_f, 1, s),
                  "pair_matvec_f32 declines when window disabled");
        }
        std::printf("x3_moe pair_matvec_f32 (cols=%d kp>1, asym+equal, n=1..16 + cold NB=2 graph): %s\n",
                    p_c, wf->has_matvec_ld() ? (ok ? "bitwise OK" : "FAILED") : "declined (x3v)");
        cudaFree(dx); cudaFree(dya_ref); cudaFree(dyb_ref); cudaFree(dya); cudaFree(dyb);

        // 3) grouped_slices_matvec_f32 (groups = 4, 8, 12 crossing XW_MAX_PARTS = 8, cols = 2048 kparts > 1)
        const int gr_r = 256, gr_c = 2048, max_g = 12;
        std::vector<Mat> slices;
        slices.reserve(size_t(max_g));
        for (int gi = 0; gi < max_g; ++gi) slices.push_back(make_dense_x3(gr_r, gr_c, 6));
        std::vector<Mat> bad_codec = {slices[0], make_dense_x3(gr_r, gr_c, 4)};
        std::vector<Mat> bad_rows = {slices[0], make_dense_x3(gr_r * 2, gr_c, 6)};
        std::vector<Mat> bad_cols = {slices[0], make_dense_x3(gr_r, gr_c / 2, 6)};
        std::vector<Mat> bad_k1 = {make_dense_x3(gr_r, gr_c, 2), make_dense_x3(gr_r, gr_c, 2)};

        check(wf->grouped_slices_matvec_f32_supported(slices.data(), 4) == wf->has_matvec_ld(),
              "grouped_slices_matvec_f32_supported matches has_matvec_ld on valid slices");
        check(!wf->grouped_slices_matvec_f32_supported(nullptr, 4), "grouped_slices_supported rejects nullptr");
        check(!wf->grouped_slices_matvec_f32_supported(slices.data(), 1), "grouped_slices_supported rejects groups<=1");
        check(!wf->grouped_slices_matvec_f32_supported(bad_codec.data(), 2), "grouped_slices_supported rejects mixed codecs");
        check(!wf->grouped_slices_matvec_f32_supported(bad_rows.data(), 2), "grouped_slices_supported rejects mismatched rows");
        check(!wf->grouped_slices_matvec_f32_supported(bad_cols.data(), 2), "grouped_slices_supported rejects mismatched cols");
        check(!wf->grouped_slices_matvec_f32_supported(bad_k1.data(), 2), "grouped_slices_supported rejects K1.0");

        for (int groups : {4, 8, 12}) {
            wf->warm_grouped_slices(slices.data(), groups);
            const size_t max_in = size_t(16) * size_t(groups) * size_t(gr_c);
            const size_t max_out = size_t(16) * size_t(groups) * size_t(gr_r);
            std::vector<__half> gx(max_in);
            for (auto & v : gx) v = __float2half(rnd());
            __half * dgx = up(gx);
            __half * dgx_slice = nullptr;
            float * dgy = nullptr, * dgy_slice = nullptr;
            ck(cudaMalloc(&dgx_slice, size_t(16) * gr_c * sizeof(__half)));
            ck(cudaMalloc(&dgy, (max_out + 2 * pad_f) * sizeof(float)));
            ck(cudaMalloc(&dgy_slice, size_t(16) * gr_r * sizeof(float)));

            if (groups == 4) {
                const size_t rchk = size_t(groups) * gr_r + 2 * pad_f;
                ck(cudaMemsetAsync(dgy, 0x5A, rchk * sizeof(float), s));
                check(!wf->grouped_slices_matvec_f32(nullptr, 4, dgx, dgy + pad_f, 1, s), "grouped_slices rejects null slices");
                check(!wf->grouped_slices_matvec_f32(slices.data(), 0, dgx, dgy + pad_f, 1, s), "grouped_slices rejects groups=0");
                check(!wf->grouped_slices_matvec_f32(slices.data(), 1, dgx, dgy + pad_f, 1, s), "grouped_slices rejects groups=1");
                check(!wf->grouped_slices_matvec_f32(bad_codec.data(), 2, dgx, dgy + pad_f, 1, s), "grouped_slices rejects mixed codecs");
                check(!wf->grouped_slices_matvec_f32(bad_rows.data(), 2, dgx, dgy + pad_f, 1, s), "grouped_slices rejects mismatched rows");
                check(!wf->grouped_slices_matvec_f32(bad_cols.data(), 2, dgx, dgy + pad_f, 1, s), "grouped_slices rejects mismatched cols");
                check(!wf->grouped_slices_matvec_f32(bad_k1.data(), 2, dgx, dgy + pad_f, 1, s), "grouped_slices rejects K1.0");
                check(!wf->grouped_slices_matvec_f32(slices.data(), 4, dgx, dgy + pad_f, 0, s), "grouped_slices rejects n=0");
                check(!wf->grouped_slices_matvec_f32(slices.data(), 4, dgx, dgy + pad_f, 17, s), "grouped_slices rejects n>max");
                check(!wf->grouped_slices_matvec_f32(slices.data(), 4, nullptr, dgy + pad_f, 1, s), "grouped_slices rejects null x");
                check(!wf->grouped_slices_matvec_f32(slices.data(), 4, dgx, nullptr, 1, s), "grouped_slices rejects null y");
                ck(cudaStreamSynchronize(s));
                check(guard_intact(down(dgy, rchk), 0, rchk), "grouped_slices rejected calls leave output unmodified");
            }

            auto build_ref = [&](int n) {
                std::vector<float> ref(size_t(n) * size_t(groups) * size_t(gr_r), 0.f);
                std::vector<__half> one_x(size_t(n) * size_t(gr_c));
                for (int gr = 0; gr < groups; ++gr) {
                    for (int t = 0; t < n; ++t) {
                        std::memcpy(one_x.data() + size_t(t) * gr_c,
                                    gx.data() + (size_t(t) * groups + size_t(gr)) * gr_c,
                                    size_t(gr_c) * sizeof(__half));
                    }
                    ck(cudaMemcpyAsync(dgx_slice, one_x.data(), one_x.size() * sizeof(__half), cudaMemcpyHostToDevice, s));
                    wf->matvec_f32(slices[size_t(gr)], dgx_slice, dgy_slice, n, s);
                    ck(cudaStreamSynchronize(s));
                    const auto one_y = down(dgy_slice, size_t(n) * size_t(gr_r));
                    for (int t = 0; t < n; ++t) {
                        std::memcpy(ref.data() + (size_t(t) * groups + size_t(gr)) * gr_r,
                                    one_y.data() + size_t(t) * gr_r,
                                    size_t(gr_r) * sizeof(float));
                    }
                }
                return ref;
            };

            if (wf->grouped_slices_matvec_f32_supported(slices.data(), groups)) {
                for (int n : {1, 5, 8, 12, 16}) {
                    const size_t n_out = size_t(n) * size_t(groups) * size_t(gr_r);
                    ck(cudaMemsetAsync(dgy, 0x5A, (n_out + 2 * pad_f) * sizeof(float), s));
                    check(wf->grouped_slices_matvec_f32(slices.data(), groups, dgx, dgy + pad_f, n, s),
                          "grouped_slices launch g=" + std::to_string(groups) + " n=" + std::to_string(n));
                    ck(cudaStreamSynchronize(s));
                    const auto got = down(dgy, n_out + 2 * pad_f);
                    const auto ref = build_ref(n);
                    check(std::memcmp(ref.data(), got.data() + pad_f, n_out * sizeof(float)) == 0,
                          "grouped_slices bitwise == matvec_f32 g=" + std::to_string(groups) + " n=" + std::to_string(n));
                    check(guard_intact(got, 0, pad_f) && guard_intact(got, pad_f + n_out, pad_f),
                          "grouped_slices no leading/trailing OOB write g=" + std::to_string(groups) + " n=" + std::to_string(n));
                }

                // Capture & replay grouped_slices_matvec_f32 in a CUDA graph (NB=2, n=16) with fresh inputs.
                if (groups == 4 || groups == 12) {
                    const int gn = 16;
                    const size_t n_out = size_t(gn) * size_t(groups) * size_t(gr_r);
                    ck(cudaStreamSynchronize(s));
                    cudaGraph_t cg = capture_graph(s, [&]() {
                        check(wf->grouped_slices_matvec_f32(slices.data(), groups, dgx, dgy + pad_f, gn, s),
                              "grouped_slices inside graph capture g=" + std::to_string(groups));
                    });
                    GraphExec exec(instantiate_graph(cg));
                    for (size_t i = 0; i < size_t(gn) * size_t(groups) * size_t(gr_c); ++i) gx[i] = __float2half(rnd());
                    ck(cudaMemcpyAsync(dgx, gx.data(), size_t(gn) * size_t(groups) * size_t(gr_c) * sizeof(__half),
                                       cudaMemcpyHostToDevice, s));
                    ck(cudaMemsetAsync(dgy, 0x5A, (n_out + 2 * pad_f) * sizeof(float), s));
                    ck(cudaGraphLaunch(exec.get(), s));
                    ck(cudaStreamSynchronize(s));
                    const auto got = down(dgy, n_out + 2 * pad_f);
                    const auto ref = build_ref(gn);
                    check(std::memcmp(ref.data(), got.data() + pad_f, n_out * sizeof(float)) == 0,
                          "grouped_slices graph replay bitwise == matvec_f32 g=" + std::to_string(groups));
                    check(guard_intact(got, 0, pad_f) && guard_intact(got, pad_f + n_out, pad_f),
                          "grouped_slices graph replay no leading/trailing OOB write g=" + std::to_string(groups));
                }
            } else {
                check(!wf->grouped_slices_matvec_f32(slices.data(), groups, dgx, dgy + pad_f, 1, s),
                      "grouped_slices declines when window disabled");
            }
            cudaFree(dgx); cudaFree(dgx_slice); cudaFree(dgy); cudaFree(dgy_slice);
        }

        // 4) Unwarmed capture decline + cold NB=2 capture immediately after warm_grouped_slices (8 x 2048 x 2048,
        //    scratch > 2.6 MB, strictly exceeding all previous sc.win_cap allocations).
        if (wf->has_matvec_ld()) {
            const int bg = 8, br = 2048, bc = 2048, gn = 16;
            std::vector<Mat> bsl;
            bsl.reserve(size_t(bg));
            for (int gi = 0; gi < bg; ++gi) bsl.push_back(make_dense_x3(br, bc, 6));
            std::vector<__half> bgx(size_t(gn) * bg * bc);
            for (auto & v : bgx) v = __float2half(rnd());
            __half * dbgx = up(bgx);
            __half * dbgx_sl = nullptr;
            float * dbgy = nullptr, * dbgy_sl = nullptr;
            const size_t n_out = size_t(gn) * bg * br;
            ck(cudaMalloc(&dbgx_sl, size_t(gn) * bc * sizeof(__half)));
            ck(cudaMemsetAsync(dbgx_sl, 0, size_t(gn) * bc * sizeof(__half), s));
            ck(cudaMalloc(&dbgy, (n_out + 2 * pad_f) * sizeof(float)));
            ck(cudaMalloc(&dbgy_sl, size_t(gn) * br * sizeof(float)));

            bool declined_grp = false;
            ck(cudaStreamSynchronize(s));
            cudaGraph_t cg_dec = capture_graph(s, [&]() {
                declined_grp = !wf->grouped_slices_matvec_f32(bsl.data(), bg, dbgx, dbgy + pad_f, gn, s);
                if (declined_grp) wf->matvec_f32(bsl[0], dbgx_sl, dbgy_sl, gn, s);
            });
            check(declined_grp, "grouped_slices declines cleanly inside capture when unwarmed");
            GraphExec ge_dec(instantiate_graph(cg_dec));

            wf->warm_grouped_slices(bsl.data(), bg);
            cudaGraph_t cg_cold = capture_graph(s, [&]() {
                check(wf->grouped_slices_matvec_f32(bsl.data(), bg, dbgx, dbgy + pad_f, gn, s),
                      "grouped_slices cold NB=2 capture immediately after warm_grouped_slices");
            });
            GraphExec ge_cold(instantiate_graph(cg_cold));
            ck(cudaMemsetAsync(dbgy, 0x5A, (n_out + 2 * pad_f) * sizeof(float), s));
            ck(cudaGraphLaunch(ge_cold.get(), s));
            ck(cudaGraphLaunch(ge_dec.get(), s));
            ck(cudaStreamSynchronize(s));
            const auto got = down(dbgy, n_out + 2 * pad_f);
            std::vector<float> ref(n_out, 0.f);
            std::vector<__half> one_x(size_t(gn) * bc);
            for (int gr = 0; gr < bg; ++gr) {
                for (int t = 0; t < gn; ++t) {
                    std::memcpy(one_x.data() + size_t(t) * bc,
                                bgx.data() + (size_t(t) * bg + size_t(gr)) * bc, size_t(bc) * sizeof(__half));
                }
                ck(cudaMemcpyAsync(dbgx_sl, one_x.data(), one_x.size() * sizeof(__half), cudaMemcpyHostToDevice, s));
                wf->matvec_f32(bsl[size_t(gr)], dbgx_sl, dbgy_sl, gn, s);
                ck(cudaStreamSynchronize(s));
                const auto one_y = down(dbgy_sl, size_t(gn) * br);
                for (int t = 0; t < gn; ++t)
                    std::memcpy(ref.data() + (size_t(t) * bg + size_t(gr)) * br,
                                one_y.data() + size_t(t) * br, size_t(br) * sizeof(float));
            }
            check(std::memcmp(ref.data(), got.data() + pad_f, n_out * sizeof(float)) == 0,
                  "grouped_slices cold NB=2 graph replay bitwise == matvec_f32");
            check(guard_intact(got, 0, pad_f) && guard_intact(got, pad_f + n_out, pad_f),
                  "grouped_slices cold NB=2 graph replay no leading/trailing OOB write");
            cudaFree(dbgx); cudaFree(dbgx_sl); cudaFree(dbgy); cudaFree(dbgy_sl);
        }
        std::printf("x3_moe grouped_slices_matvec_f32 (g={4,8,12}, %dx%d kp>1, n=1..16 + cold NB=2 graph): %s\n",
                    gr_r, gr_c, wf->has_matvec_ld() ? (ok ? "bitwise OK" : "FAILED") : "declined (x3v)");
    }

    {   // Uniform-slot Mat from load_into() (m.aux == nullptr, m.layout == slot_bytes): dequant_h and
        // dequant_rows_h must match descriptor-backed load() bit-for-bit (used by DS41 heavy-expert cuBLAS).
        const int rows = 384, cols = 512;
        const uint32_t words = 48;  // KH = 6
        const X3Record rec = x3_record_make(rows, cols, words, X3_CODEC_MUL1);
        std::vector<char> raw_u;
        raw_u.insert(raw_u.end(), reinterpret_cast<const char *>(&rec),
                     reinterpret_cast<const char *>(&rec) + sizeof rec);
        for (size_t i = 0; i < size_t(rows / 16) * (cols / 16) * words; ++i) {
            const uint16_t w = uint16_t(lcg() >> 16);
            raw_u.insert(raw_u.end(), reinterpret_cast<const char *>(&w), reinterpret_cast<const char *>(&w) + 2);
        }
        for (int i = 0; i < cols + rows; ++i) {
            const __half h = __float2half(0.5f + std::fabs(rnd()));
            raw_u.insert(raw_u.end(), reinterpret_cast<const char *>(&h), reinterpret_cast<const char *>(&h) + 2);
        }
        const Mat m_desc = wf->load(raw_u, rows, cols, upload, s);
        size_t slot_b = 0;
        check(wf->expert_slot_layout(GGML_X3, rows, cols, raw_u.size(), slot_b) &&
                  slot_b == raw_u.size() - sizeof(X3Record),
              "uniform-slot layout size");
        std::vector<char> host_slot(slot_b);
        Mat m_slot{};
        check(wf->load_into(raw_u.data(), raw_u.size(), rows, cols, host_slot.data(), slot_b, nullptr, 0, m_slot),
              "uniform-slot load_into");
        void * d_slot = nullptr;
        ck(cudaMalloc(&d_slot, slot_b));
        ck(cudaMemcpyAsync(d_slot, host_slot.data(), slot_b, cudaMemcpyHostToDevice, s));
        m_slot.p = d_slot;
        check(m_slot.aux == nullptr && m_slot.layout == uint32_t(slot_b), "uniform-slot Mat fields");

        const size_t el = size_t(rows) * size_t(cols);
        __half * dq_ref = nullptr, * dq_slot = nullptr, * dq_rng_ref = nullptr, * dq_rng_slot = nullptr;
        ck(cudaMalloc(&dq_ref, el * 2));
        ck(cudaMalloc(&dq_slot, el * 2));
        const size_t rng_el = size_t(128) * size_t(cols);
        ck(cudaMalloc(&dq_rng_ref, rng_el * 2));
        ck(cudaMalloc(&dq_rng_slot, rng_el * 2));
        wf->dequant_h(m_desc, dq_ref, s);
        wf->dequant_h(m_slot, dq_slot, s);
        check(wf->dequant_rows_h(m_desc, dq_rng_ref, 128, 128, s), "desc dequant_rows_h");
        check(wf->dequant_rows_h(m_slot, dq_rng_slot, 128, 128, s), "uniform-slot dequant_rows_h");
        ck(cudaStreamSynchronize(s));
        std::vector<uint16_t> h_ref(el), h_slot(el), hr_ref(rng_el), hr_slot(rng_el);
        ck(cudaMemcpy(h_ref.data(), dq_ref, el * 2, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(h_slot.data(), dq_slot, el * 2, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(hr_ref.data(), dq_rng_ref, rng_el * 2, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(hr_slot.data(), dq_rng_slot, rng_el * 2, cudaMemcpyDeviceToHost));
        check(std::memcmp(h_ref.data(), h_slot.data(), el * 2) == 0,
              "uniform-slot dequant_h bitwise == descriptor dequant_h");
        check(std::memcmp(hr_ref.data(), hr_slot.data(), rng_el * 2) == 0,
              "uniform-slot dequant_rows_h bitwise == descriptor dequant_rows_h");
        std::printf("x3_moe uniform-slot dequant_h + dequant_rows_h: bitwise OK\n");
        cudaFree(dq_ref); cudaFree(dq_slot); cudaFree(dq_rng_ref); cudaFree(dq_rng_slot); cudaFree(d_slot);
    }

    {   // Padded slots (x3_record.hpp): a strided bank whose slots hold different widths, 1.0 bpw included. Every launch
        // equals the descriptor bank of the same experts bit for bit, whatever slot an expert sits in; every K1.0 output
        // is also checked against a host GEMV of its dequantised weights.
        constexpr int KH[E] = {2, 5, 3, 4, 16, 5};
        const int slot_of[E] = {4, 0, 5, 2, 1, 3};
        for (const auto & dims : {std::array<int, 2>{512, 1024}, std::array<int, 2>{1024, 512}, std::array<int, 2>{384, 3072}}) {
            const int rows = dims[0], cols = dims[1];
            const size_t slot_b = x3_padded_slot_bytes(rows, cols, 128);
            std::vector<char> recs, slots(size_t(E) * slot_b, char(0x5a));  // the unused tails stay 0x5a
            std::vector<uint8_t> layouts(E);
            for (int e = 0; e < E; ++e) {
                const X3Record rec = x3_record_make(uint32_t(rows), uint32_t(cols), uint32_t(8 * KH[e]), X3_CODEC_MUL1);
                std::vector<uint16_t> tr(x3_trellis_bytes(rows, cols, rec.words) / 2);
                for (auto & w : tr) w = uint16_t(lcg() >> 16);
                std::vector<__half> sc(size_t(rows) + size_t(cols));
                for (auto & h : sc) h = __float2half(0.5f + std::fabs(rnd()));
                auto put = [&](const void * p, size_t n) { recs.insert(recs.end(), static_cast<const char *>(p), static_cast<const char *>(p) + n); };
                put(&rec, sizeof rec); put(tr.data(), tr.size() * 2); put(sc.data(), sc.size() * 2);
                char * sl = slots.data() + size_t(slot_of[e]) * slot_b;
                std::memcpy(sl, &rec, sizeof rec);
                std::memcpy(sl + x3_slot_trellis_offset(rows, cols), tr.data(), tr.size() * 2);
                std::memcpy(sl + x3_slot_suh_offset(), sc.data(), sc.size() * 2);
                layouts[size_t(slot_of[e])] = uint8_t(KH[e]);
            }
            size_t got_slot = 0;
            check(wf->expert_slot_layout(GGML_X3, rows, cols, slot_b, got_slot) && got_slot == slot_b, "padded slot layout");
            wf->validate_expert_slot(slots.data(), slot_b, rows, cols);
            wf->warm_expert_bank(rows, cols, slot_b);
            const Mat ref = wf->load(recs, rows * E, cols, upload, s);
            char * d_slots = up(slots);
            Mat bank{d_slots, GGML_X3, rows * E, cols, nullptr, wf, nullptr, uint32_t(slot_b)};
            bank.slot_layouts = layouts.data();
            check(!wf->can_expert_matvec2(bank, bank, rows), "padded banks are not paired into one pass");
            __half * wd; ck(cudaMalloc(&wd, size_t(E) * rows * cols * 2));
            wf->dequant_h(ref, wd, s); ck(cudaStreamSynchronize(s));
            const auto W = down(wd, size_t(E) * rows * cols);
            for (int per_slot = 0; per_slot < 2; ++per_slot)
                for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 12}) {
                    std::vector<int> er(size_t(n) * topk), sr(er.size());
                    for (size_t i = 0; i < er.size(); ++i) {
                        er[i] = n > 1 && i % 7 == 3 ? -1 : int((i * 5 + size_t(n)) % E);  // some assignments belong to another launch
                        sr[i] = er[i] < 0 ? -1 : slot_of[er[i]];
                    }
                    const size_t el = er.size() * size_t(rows);
                    std::vector<__half> x((per_slot ? er.size() : size_t(n)) * size_t(cols));
                    for (auto & v : x) v = __float2half(rnd());
                    __half * dx = up(x); int * de = up(er), * ds = up(sr);
                    __nv_bfloat16 * y0, * y1; ck(cudaMalloc(&y0, el * 2)); ck(cudaMalloc(&y1, el * 2));
                    ck(cudaMemsetAsync(y0, 0xA5, el * 2, s)); ck(cudaMemsetAsync(y1, 0xA5, el * 2, s));
                    wf->expert_matvec(ref, dx, y0, rows, de, n, topk, per_slot != 0, s);
                    wf->expert_matvec(bank, dx, y1, rows, ds, n, topk, per_slot != 0, s);
                    ck(cudaStreamSynchronize(s));
                    const auto a = down(y0, el), b = down(y1, el);
                    check(!std::memcmp(a.data(), b.data(), el * 2), "padded bank matvec == descriptor bank, n = " + std::to_string(n));
                    double e2 = 0, r2 = 0;
                    for (size_t i = 0; i < er.size(); ++i) {
                        if (er[i] < 0 || KH[er[i]] != 2) continue;
                        const __half * xi = x.data() + (per_slot ? i : i / topk) * size_t(cols);
                        for (int r = 0; r < rows; ++r) {
                            double w = 0;
                            for (int c = 0; c < cols; ++c) w += double(__half2float(W[(size_t(er[i]) * rows + r) * cols + c])) * __half2float(xi[c]);
                            const double d = double(__bfloat162float(b[i * size_t(rows) + size_t(r)])) - w;
                            e2 += d * d; r2 += w * w;
                        }
                    }
                    if (r2 > 0) check(std::sqrt(e2 / r2) < 1e-2, "K1.0 expert matvec vs host GEMV");
                    cudaFree(dx); cudaFree(de); cudaFree(ds); cudaFree(y0); cudaFree(y1);
                }
            // prompt path: narrow, wide64, and wide128 passes for every width (incl. KH=2 at 96); layouts given, absent, device counts
            const int cnt_e[E] = {96, 1, 81, 33, 17, 64}, cap = 96;
            int total = 0;
            std::vector<int> ce(E), cs(E), ge(size_t(E) * cap, -1), gs(ge);
            for (int e = 0; e < E; ++e) {
                ce[size_t(e)] = cs[size_t(slot_of[e])] = cnt_e[e];
                for (int i = 0; i < cnt_e[e]; ++i) ge[size_t(e) * cap + i] = gs[size_t(slot_of[e]) * cap + i] = total++;
            }
            std::vector<__half> x(size_t(total) * cols);
            for (auto & v : x) v = __float2half(rnd());
            __half * dx = up(x); int * dge = up(ge), * dgs = up(gs), * dcs = up(cs);
            const size_t el = size_t(total) * rows;
            __nv_bfloat16 * y; ck(cudaMalloc(&y, el * 2));
            auto gemm = [&](const Mat & m, const int * dc, const int * hc, const int * dg) {
                ck(cudaMemsetAsync(y, 0xA5, el * 2, s));
                check(hc ? wf->expert_gemm_with_host_counts(m, dx, y, rows, dc, hc, dg, cap, E, 1, true, s)
                         : wf->expert_gemm(m, dx, y, rows, dc, dg, cap, E, 1, true, s), "padded bank expert_gemm");
                ck(cudaStreamSynchronize(s));
                wf->check_expert_slots();
                return down(y, el);
            };
            const auto want = gemm(ref, nullptr, ce.data(), dge);
            Mat unnamed = bank;
            unnamed.slot_layouts = nullptr;
            auto same = [&](const std::vector<__nv_bfloat16> & g) { return !std::memcmp(g.data(), want.data(), el * 2); };
            check(same(gemm(bank, nullptr, cs.data(), dgs)), "padded bank gemm, layouts from the caller");
            check(same(gemm(unnamed, nullptr, cs.data(), dgs)), "padded bank gemm, layouts read from the slots");
            check(same(gemm(bank, dcs, nullptr, dgs)), "padded bank gemm, device counts");

            // A slot that changed under the caller's table, and a slot with no record: reported, never silent.
            auto throws = [&](auto && fn) { try { fn(); } catch (const std::exception &) { return true; } return false; };
            if (wf->has_matvec_ld() && rows % x3::XW_PMOE_WIDE_COLS == 0) {
                auto stale = layouts;
                std::swap(stale[size_t(slot_of[0])], stale[size_t(slot_of[1])]);
                Mat m = bank;
                m.slot_layouts = stale.data();
                check(throws([&] { (void) gemm(m, nullptr, cs.data(), dgs); }), "a stale layout table is detected");
                check(same(gemm(bank, nullptr, cs.data(), dgs)), "the bank still works after the report");
            }
            // Padded-bank expert_matvec_dedup and paired expert_matvec_dedup2 (same layout, different per-slot widths)
            {
                constexpr int DS = x3::XW_DMAP_STRIDE, DC = x3::XW_DMAP_COLS;
                // Second padded bank with shifted slot widths (exercises independent codec0 != codec1 in xw_dmap_build_k<true>)
                std::vector<char> recs2, slots2(size_t(E) * slot_b, char(0x5a));
                for (int e = 0; e < E; ++e) {
                    const int kh2 = KH[(e + 1) % E];
                    const X3Record rec = x3_record_make(uint32_t(rows), uint32_t(cols), uint32_t(8 * kh2), X3_CODEC_MUL1);
                    std::vector<uint16_t> tr(x3_trellis_bytes(rows, cols, rec.words) / 2);
                    for (auto & w : tr) w = uint16_t(lcg() >> 16);
                    std::vector<__half> sc(size_t(rows) + size_t(cols));
                    for (auto & h : sc) h = __float2half(0.5f + std::fabs(rnd()));
                    auto put2 = [&](const void * p, size_t n) { recs2.insert(recs2.end(), static_cast<const char *>(p), static_cast<const char *>(p) + n); };
                    put2(&rec, sizeof rec); put2(tr.data(), tr.size() * 2); put2(sc.data(), sc.size() * 2);
                    char * sl = slots2.data() + size_t(slot_of[e]) * slot_b;
                    std::memcpy(sl, &rec, sizeof rec);
                    std::memcpy(sl + x3_slot_trellis_offset(rows, cols), tr.data(), tr.size() * 2);
                    std::memcpy(sl + x3_slot_suh_offset(), sc.data(), sc.size() * 2);
                }
                const Mat ref2 = wf->load(recs2, rows * E, cols, upload, s);
                char * d_slots2 = up(slots2);
                Mat bank2{d_slots2, GGML_X3, rows * E, cols, nullptr, wf, nullptr, uint32_t(slot_b)};
                const int n_tok = 8, ng = 10;
                std::vector<int> dm_ref(size_t(ng) * DS, 0), dm_pad(size_t(ng) * DS, 0);
                int out_c = 0;
                for (int gi = 0; gi < ng; ++gi) {
                    int * r0 = dm_ref.data() + size_t(gi) * DS;
                    int * r1 = dm_pad.data() + size_t(gi) * DS;
                    if (gi == 3 || gi == 9) { r0[0] = r1[0] = -1; r0[1] = r1[1] = 2; continue; }
                    const int e = (gi * 5 + 1) % E;
                    const int c = 1 + (gi % 4);
                    r0[0] = e; r1[0] = slot_of[e];
                    r0[1] = r1[1] = c;
                    for (int k = 0; k < c; ++k) {
                        const int ir = (gi + k * 3) % n_tok, orow = out_c++;
                        r0[2 + k] = r1[2 + k] = ir;
                        r0[2 + DC + k] = r1[2 + DC + k] = orow;
                    }
                }
                std::vector<__half> xdm(size_t(n_tok) * size_t(cols));
                for (auto & v : xdm) v = __float2half(rnd());
                __half * dxdm = up(xdm); int * dmr = up(dm_ref), * dmp = up(dm_pad);
                const size_t el_dm = size_t(out_c + 1) * size_t(rows);
                __nv_bfloat16 * ra_d = nullptr, * rb_d = nullptr, * pa_d = nullptr, * pb_d = nullptr;
                ck(cudaMalloc(&ra_d, el_dm * 2)); ck(cudaMalloc(&rb_d, el_dm * 2));
                ck(cudaMalloc(&pa_d, el_dm * 2)); ck(cudaMalloc(&pb_d, el_dm * 2));
                ck(cudaMemsetAsync(ra_d, 0xA5, el_dm * 2, s)); ck(cudaMemsetAsync(rb_d, 0xA5, el_dm * 2, s));
                ck(cudaMemsetAsync(pa_d, 0xA5, el_dm * 2, s)); ck(cudaMemsetAsync(pb_d, 0xA5, el_dm * 2, s));
                wf->expert_matvec_dedup(ref, dxdm, ra_d, rows, dmr, ng, s);
                wf->expert_matvec_dedup(ref2, dxdm, rb_d, rows, dmr, ng, s);
                wf->expert_matvec_dedup2(bank, bank2, dxdm, pa_d, pb_d, rows, dmp, ng, s);
                ck(cudaStreamSynchronize(s));
                wf->check_expert_slots();
                const auto dra = down(ra_d, el_dm), drb = down(rb_d, el_dm);
                const auto dpa = down(pa_d, el_dm), dpb = down(pb_d, el_dm);
                check(std::memcmp(dra.data(), dpa.data(), el_dm * 2) == 0 &&
                      std::memcmp(drb.data(), dpb.data(), el_dm * 2) == 0,
                      "padded bank expert_matvec_dedup2 (mixed KH gate != up) == descriptor banks bit-for-bit");
                // Corrupt a record in bank2 only and confirm expert_matvec_dedup2 reports the fault.
                ck(cudaMemsetAsync(d_slots2 + size_t(slot_of[1]) * slot_b, 0, sizeof(X3Record), s));
                wf->expert_matvec_dedup2(bank, bank2, dxdm, pa_d, pb_d, rows, dmp, ng, s);
                ck(cudaStreamSynchronize(s));
                check(throws([&] { wf->check_expert_slots(); }), "padded expert_matvec_dedup2 reports bad bankB record");
                check(!throws([&] { wf->check_expert_slots(); }), "padded dedup2 fault reported once");
                cudaFree(d_slots2); cudaFree(dxdm); cudaFree(dmr); cudaFree(dmp);
                cudaFree(ra_d); cudaFree(rb_d); cudaFree(pa_d); cudaFree(pb_d);
            }
            ck(cudaMemsetAsync(d_slots + size_t(slot_of[2]) * slot_b, 0, sizeof(X3Record), s));
            check(throws([&] { (void) gemm(unnamed, nullptr, cs.data(), dgs); }), "expert_gemm refuses a slot without a record");
            int * d1 = up(std::vector<int>{slot_of[2], slot_of[0]});
            wf->expert_matvec(bank, dx, y, rows, d1, 1, topk, false, s);
            ck(cudaStreamSynchronize(s));
            check(throws([&] { wf->check_expert_slots(); }), "expert_matvec reports a slot without a record");
            check(!throws([&] { wf->check_expert_slots(); }), "a report is given once");
            std::printf("x3_moe padded slots %dx%d: matvec n = 1..12, dedup2, gemm and wrong-slot reports checked\n", rows, cols);
            cudaFree(dx); cudaFree(dge); cudaFree(dgs); cudaFree(dcs); cudaFree(y); cudaFree(d_slots); cudaFree(wd); cudaFree(d1);
        }
    }

    std::printf(ok ? "x3_moe: OK\n" : "x3_moe: FAILED\n");
    return ok ? 0 : 1;
} catch (const std::exception & e) { std::fprintf(stderr, "x3_moe: %s\n", e.what()); return 1; }
