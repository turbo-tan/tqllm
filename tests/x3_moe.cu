// X3 routed-expert matvec (moe_window.cuh) on a bank that mixes K2 and K3 experts (an EXL3 pack does): every
// (token, slot) output must match a host GEMV of that expert's dequant_rows weights, and a token's output must be
// bit-identical whether it runs alone (n = 1) or in a batch (n = 6, the verify chunk), for both input modes.
// Two column widths: 1024 (64 k slices, one k part per part) and 3072 (192 slices, so the routed path splits k into
// parts and the partial sums of every column go through P in another order).
#include "weight_format.hpp"
#include "cpu_x3.hpp"
#include "device_caps.hpp"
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
    check(wf && wf->has_expert_matvec(), "x3 format with expert matvec");
    cudaStream_t s; ck(cudaStreamCreate(&s));

    auto upload = [](const void * h, size_t b) -> const void * { void * d; ck(cudaMalloc(&d, b)); late_copy(d, h, b); return d; };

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
            check(rel < 1e-4, "wide/narrow boundary exact vs expert_matvec");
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
        cudaFree(wd);
    };

    run_bank(512, 1024);   // rows: one 512-column item of the prompt lists
    run_bank(512, 3072);   // 192 k slices: the routed part splits its k range (kparts 2), P sums in another order

    {   // All 8 wide-pmoe codecs KH in {3,4,5,6,7,8,10,12}: bitwise parity between wide pmoe (count=65 -> 64 wide +
        // 1 narrow) and narrow pmoe (32 + 32 + 1), plus 18 consecutive large-list uploads wrapping the 16-slot pinned ring.
        const int kh_all[8] = {3, 4, 5, 6, 7, 8, 10, 12};
        const int rows = 512, cols = 1024, E8 = 8, cap = 65;
        std::vector<char> raw8;
        for (int e = 0; e < E8; ++e) {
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
        const Mat m8 = wf->load(raw8, rows * E8, cols, upload, s);
        const int total_a = E8 * cap;
        std::vector<__half> x8(size_t(total_a) * cols);
        for (auto & v : x8) v = __float2half(rnd());
        std::vector<int> cnt_wide(E8, cap), grp_wide(size_t(E8) * cap, -1);
        std::vector<int> cnt_a(E8, 32), cnt_b(E8, 32), cnt_c(E8, 1);
        std::vector<int> grp_a(size_t(E8) * 32), grp_b(size_t(E8) * 32), grp_c(E8);
        for (int e = 0; e < E8; ++e) {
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
        check(wf->expert_gemm_with_host_counts(m8, dx8, dy_narrow, rows, nullptr, cnt_a.data(), dga, 32, E8, 1, true, s),
              "all-8 codecs narrow pass a");
        check(wf->expert_gemm_with_host_counts(m8, dx8, dy_narrow, rows, nullptr, cnt_b.data(), dgb, 32, E8, 1, true, s),
              "all-8 codecs narrow pass b");
        check(wf->expert_gemm_with_host_counts(m8, dx8, dy_narrow, rows, nullptr, cnt_c.data(), dgc, 1, E8, 1, true, s),
              "all-8 codecs narrow pass c");
        ck(cudaStreamSynchronize(s));
        const auto ref_narrow = down(dy_narrow, size_t(total_a) * rows);
        int ring_diff = 0;
        for (int round = 0; round < 18; ++round) {  // 16 lists/call (~80 KiB > 32 KiB) wraps 16-slot pinned ring
            ck(cudaMemsetAsync(dy_wide, 0x5A, size_t(total_a) * rows * 2, s));
            check(wf->expert_gemm_with_host_counts(m8, dx8, dy_wide, rows, nullptr, cnt_wide.data(), dgw, cap, E8, 1, true, s),
                  "all-8 codecs wide+narrow pass");
            if (round == 0 || round == 17) {
                ck(cudaStreamSynchronize(s));
                const auto got_wide = down(dy_wide, size_t(total_a) * rows);
                if (std::memcmp(got_wide.data(), ref_narrow.data(), ref_narrow.size() * 2) != 0) ++ring_diff;
            }
        }
        ck(cudaStreamSynchronize(s));
        std::printf("x3_moe all-8 codecs KH={3,4,5,6,7,8,10,12} wide==narrow bitwise + 18-round ring wrap: %d diffs\n",
                    ring_diff);
        check(ring_diff == 0, "all-8 wide codecs bitwise equal to narrow pmoe across pinned ring wrap");
        cudaFree(dx8); cudaFree(dgw); cudaFree(dga); cudaFree(dgb); cudaFree(dgc);
        cudaFree(dy_narrow); cudaFree(dy_wide);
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
        constexpr int KH[E] = {2, 5, 3, 4, 2, 5};
        const int slot_of[E] = {4, 0, 5, 2, 1, 3};
        for (const auto & dims : {std::array<int, 2>{512, 1024}, std::array<int, 2>{1024, 512}, std::array<int, 2>{384, 3072}}) {
            const int rows = dims[0], cols = dims[1];
            const size_t slot_b = x3_padded_slot_bytes(rows, cols, 40);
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
            // prompt path: narrow and wide passes for every width; layouts given, absent (read from the slots), device counts
            const int cnt_e[E] = {75, 1, 48, 33, 17, 64}, cap = 75;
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
            if (rows % x3::XW_PMOE_COLS == 0) {
                auto stale = layouts;
                std::swap(stale[size_t(slot_of[0])], stale[size_t(slot_of[1])]);
                Mat m = bank;
                m.slot_layouts = stale.data();
                check(throws([&] { (void) gemm(m, nullptr, cs.data(), dgs); }), "a stale layout table is detected");
                check(same(gemm(bank, nullptr, cs.data(), dgs)), "the bank still works after the report");
            }
            ck(cudaMemsetAsync(d_slots + size_t(slot_of[2]) * slot_b, 0, sizeof(X3Record), s));
            check(throws([&] { (void) gemm(unnamed, nullptr, cs.data(), dgs); }), "expert_gemm refuses a slot without a record");
            int * d1 = up(std::vector<int>{slot_of[2], slot_of[0]});
            wf->expert_matvec(bank, dx, y, rows, d1, 1, topk, false, s);
            ck(cudaStreamSynchronize(s));
            check(throws([&] { wf->check_expert_slots(); }), "expert_matvec reports a slot without a record");
            check(!throws([&] { wf->check_expert_slots(); }), "a report is given once");
            std::printf("x3_moe padded slots %dx%d: matvec n = 1..12, gemm and wrong-slot reports checked\n", rows, cols);
            cudaFree(dx); cudaFree(dge); cudaFree(dgs); cudaFree(dcs); cudaFree(y); cudaFree(d_slots); cudaFree(wd); cudaFree(d1);
        }
    }

    std::printf(ok ? "x3_moe: OK\n" : "x3_moe: FAILED\n");
    return ok ? 0 : 1;
} catch (const std::exception & e) { std::fprintf(stderr, "x3_moe: %s\n", e.what()); return 1; }
