// CPU decode experts beside a captured graph (src/experts/moe_cpu_pool.hpp, moe_cpu_post / moe_cpu_wait):
//  - the rows the threads return equal a single-threaded reference of the same arithmetic, bit for bit, and the rows of
//    assignments outside the CPU set are left alone;
//  - a token's rows do not depend on the other tokens of the step (one token per job == five per job): greedy text with
//    and without MTP drafts stays the same;
//  - many jobs through one captured graph, replayed, hand over correctly (job numbers, late threads);
//  - the pool reading its experts in place from a pinned host-expert set (the Q4_K / Q5_K / Q6_K loaders' K4 / K5 / K6
//    rows, bind_host_layer) returns the rows of the GGUF-layout copy bit for bit, and holds no expert bytes of its own:
//    host RAM holds each expert once.
#include "../src/experts/moe_cpu_pool.hpp"
#include "../src/experts/moe_kernels.cuh"
#include "../src/formats/weight/weight_format.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_)); } while (0)

static uint16_t f2bf(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
static float bfr(float v) { const uint32_t u = uint32_t(f2bf(v)) << 16; float o; std::memcpy(&o, &u, 4); return o; }

// random K-quant rows with sane fp16 scales (as tests/cpu_kquant.cpp)
static std::vector<uint8_t> rows(uint32_t type, int nrows, int cols, std::mt19937 & rng) {
    const int64_t rb = tqllm::cpu::kq_row_bytes(type, cols);
    std::vector<uint8_t> w(size_t(rb * nrows));
    for (auto & b : w) b = uint8_t(rng());
    const int bb = int(rb / (cols / 256));
    for (int64_t k = 0; k < int64_t(w.size()) / bb; ++k) {
        uint8_t * p = w.data() + k * bb;
        const uint16_t d = uint16_t(0x1400 + rng() % 0x0400), m = uint16_t(0x1000 + rng() % 0x0400);
        const int off = type == 14 ? 208 : 0;
        std::memcpy(p + off, &d, 2);
        if (type != 14) std::memcpy(p + off + 2, &m, 2);
    }
    return w;
}

int main() {
    const int H = 512, F = 512, E = 16, K = 4, N = 5, layers = 2, ncpu = 6, ncold = 10;
    std::mt19937 rng(11);
    // cold flags: experts 0, 3, 5, 8, 11, 14 the CPU set (2), 1, 2, 7, 9 host experts read over PCIe (1), the rest VRAM
    std::vector<char> cold(E, 0);
    for (int e : {0, 3, 5, 8, 11, 14}) cold[size_t(e)] = 2;
    for (int e : {1, 2, 7, 9}) cold[size_t(e)] = 1;
    std::vector<int> slot(E, -1);
    { int c = 0; for (int e = 0; e < E; ++e) if (cold[size_t(e)] == 2) slot[size_t(e)] = c++; }
    // per layer the GGUF rows of the 10 host experts (expert order); lw: the CPU set's rows (the copy set_layer takes)
    struct Lw { uint32_t td; std::vector<uint8_t> g, u, d; };
    std::vector<Lw> host(layers), lw(layers);
    for (int l = 0; l < layers; ++l) {
        const uint32_t td = l ? 13u : 14u;
        host[size_t(l)] = {td, rows(12, ncold * F, H, rng), rows(12, ncold * F, H, rng), rows(td, ncold * H, F, rng)};
        lw[size_t(l)].td = td;
        const int64_t bg = tqllm::cpu::kq_row_bytes(12, H) * F, bd = tqllm::cpu::kq_row_bytes(td, F) * H;
        for (int e = 0, c = 0; e < E; ++e) {
            if (!cold[size_t(e)]) continue;
            if (cold[size_t(e)] == 2) {
                const auto & h = host[size_t(l)];
                lw[size_t(l)].g.insert(lw[size_t(l)].g.end(), h.g.begin() + c * bg, h.g.begin() + (c + 1) * bg);
                lw[size_t(l)].u.insert(lw[size_t(l)].u.end(), h.u.begin() + c * bg, h.u.begin() + (c + 1) * bg);
                lw[size_t(l)].d.insert(lw[size_t(l)].d.end(), h.d.begin() + c * bd, h.d.begin() + (c + 1) * bd);
            }
            ++c;
        }
    }
    // pool A: the GGUF-layout copy (the path before bind_host_layer)
    tqllm::MoeCpuPool copy(H, F, layers);
    for (int l = 0; l < layers; ++l)
        copy.set_layer(l, 12, 12, lw[size_t(l)].td, lw[size_t(l)].g, lw[size_t(l)].u, lw[size_t(l)].d, ncpu);
    // pool B: the host experts loaded as the engine loads its --moe-host-mb set (format loader into mapped pinned memory,
    // device pointers as host_put returns them), the CPU set bound in place
    size_t pinned = 0;
    std::vector<void *> blocks;
    const tqllm::Upload to_host = [&](const void * h, size_t b) -> const void * {
        void * p = nullptr, * d = nullptr;
        CK(cudaHostAlloc(&p, b, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memcpy(p, h, b);
        blocks.push_back(p), pinned += b;
        CK(cudaHostGetDevicePointer(&d, p, 0));
        return d;
    };
    auto load = [&](uint32_t type, const std::vector<uint8_t> & raw, int r, int c) {
        const std::vector<char> v(raw.begin(), raw.end());
        return tqllm::weight_format(type)->load(v, r, c, to_host, nullptr);
    };
    std::vector<tqllm::Mat> mg(layers), mu(layers), md(layers);
    tqllm::MoeCpuPool inplace(H, F, layers);
    int fails = 0;
    for (int l = 0; l < layers; ++l) {
        const auto & h = host[size_t(l)];
        mg[size_t(l)] = load(12, h.g, ncold * F, H), mu[size_t(l)] = load(12, h.u, ncold * F, H), md[size_t(l)] = load(h.td, h.d, ncold * H, F);
        const int n = inplace.bind_host_layer(l, mg[size_t(l)], mu[size_t(l)], md[size_t(l)], cold);
        if (n != ncpu) { std::fprintf(stderr, "FAIL layer %d: bound %d CPU experts, want %d\n", l, n, ncpu); ++fails; }
    }
    CK(cudaDeviceSynchronize());
    // RAM: the pinned set holds every host expert once; the in-place pool adds nothing
    size_t want_pinned = 0, want_view = 0;
    for (int l = 0; l < layers; ++l) {
        const uint32_t kd = host[size_t(l)].td == 13 ? tqllm::cpu::kK5 : tqllm::cpu::kK6;
        const size_t gu = size_t(tqllm::cpu::kq_row_bytes(tqllm::cpu::kK4, H) + tqllm::cpu::kq_aux_row_bytes(tqllm::cpu::kK4, H)) * F;
        const size_t dn = size_t(tqllm::cpu::kq_row_bytes(kd, F) + tqllm::cpu::kq_aux_row_bytes(kd, F)) * H;
        want_pinned += size_t(ncold) * (2 * gu + dn), want_view += size_t(ncpu) * (2 * gu + dn);
    }
    std::printf("host expert bytes: pinned set %zu, in-place pool copies %zu (reads %zu in place); GGUF-copy pool %zu\n", pinned,
                inplace.bytes(), inplace.view_bytes(), copy.bytes());
    if (pinned != want_pinned) { std::fprintf(stderr, "FAIL pinned set %zu bytes, want %zu\n", pinned, want_pinned); ++fails; }
    if (inplace.bytes() != 0) { std::fprintf(stderr, "FAIL the in-place pool holds %zu expert bytes of its own (a second copy)\n", inplace.bytes()); ++fails; }
    if (inplace.view_bytes() != want_view) { std::fprintf(stderr, "FAIL in-place view %zu bytes, want %zu\n", inplace.view_bytes(), want_view); ++fails; }
    if (copy.view_bytes() != 0 || copy.bytes() == 0) { std::fprintf(stderr, "FAIL copy pool byte counts\n"); ++fails; }
    {  // a Mat outside host memory is not bound (the caller keeps those experts on the PCIe path)
        tqllm::MoeCpuPool probe(H, F, layers);
        tqllm::Mat dev = mg[0];
        void * d = nullptr;
        CK(cudaMalloc(&d, 256));
        dev.p = d;
        if (probe.bind_host_layer(0, dev, mu[0], md[0], cold) != 0) { std::fprintf(stderr, "FAIL device memory bound as host experts\n"); ++fails; }
        CK(cudaFree(d));
    }
    copy.start(3);
    inplace.start(3);
    std::vector<__half> x(size_t(N) * H);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & v : x) v = __float2half(nd(rng));
    std::vector<int> ids(size_t(N) * K);
    for (int t = 0; t < N; ++t) {
        std::vector<int> pick(E);
        for (int i = 0; i < E; ++i) pick[size_t(i)] = i;
        std::shuffle(pick.begin(), pick.end(), rng);
        for (int k = 0; k < K; ++k) ids[size_t(t * K + k)] = pick[size_t(k)];
    }
    ids[size_t(K)] = 0, ids[0] = 0;  // expert 0 (CPU) routed by tokens 0 and 1
    int *d_ids, *d_slot, *d_dev;
    __half * d_x;
    __nv_bfloat16 * d_out;
    CK(cudaMalloc(&d_ids, ids.size() * 4)); CK(cudaMalloc(&d_slot, slot.size() * 4));
    CK(cudaMalloc(&d_dev, 2 * (3 + tqllm::MoeCpuReq::kMaxAssign) * 4)); CK(cudaMemset(d_dev, 0, 2 * (3 + tqllm::MoeCpuReq::kMaxAssign) * 4));
    CK(cudaMalloc(&d_x, x.size() * 2)); CK(cudaMalloc(&d_out, size_t(N) * K * H * 2));
    CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot, slot.data(), slot.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    auto link_of = [&](tqllm::MoeCpuPool & pool, int * dev) {
        return tqllm_cuda::MoeCpuLink{pool.req_dev(), static_cast<__half *>(pool.x_dev()), static_cast<const __nv_bfloat16 *>(pool.out_dev()),
                                      reinterpret_cast<const unsigned *>(pool.done_dev()), reinterpret_cast<unsigned *>(dev),
                                      reinterpret_cast<unsigned *>(dev + 1), dev + 3, dev + 2};
    };
    const tqllm_cuda::MoeCpuLink link_copy = link_of(copy, d_dev), link = link_of(inplace, d_dev + 3 + tqllm::MoeCpuReq::kMaxAssign);
    // reference: one assignment at a time, the GGUF-layout arithmetic on one thread
    auto reference = [&](int l, int e, int t, std::vector<uint16_t> & y) {
        const auto & w = lw[size_t(l)];
        std::vector<float> xf(H), g(F), u(F), a(F), o(H);
        for (int j = 0; j < H; ++j) xf[size_t(j)] = __half2float(x[size_t(t) * H + j]);
        tqllm::cpu::Xq xq, aq;
        tqllm::cpu::quantize_x(xf.data(), H, xq);
        const int64_t rg = tqllm::cpu::kq_row_bytes(12, H), rd = tqllm::cpu::kq_row_bytes(w.td, F);
        tqllm::cpu::kq_matvec(12, w.g.data() + int64_t(e) * F * rg, H, xq, 0, F, g.data());
        tqllm::cpu::kq_matvec(12, w.u.data() + int64_t(e) * F * rg, H, xq, 0, F, u.data());
        for (int j = 0; j < F; ++j) {
            const float gv = bfr(g[size_t(j)]), uv = bfr(u[size_t(j)]);
            a[size_t(j)] = bfr(gv / (1.f + std::exp(-gv)) * uv);
        }
        tqllm::cpu::quantize_x(a.data(), F, aq);
        tqllm::cpu::kq_matvec(w.td, w.d.data() + int64_t(e) * H * rd, F, aq, 0, H, o.data());
        y.resize(size_t(H));
        for (int j = 0; j < H; ++j) y[size_t(j)] = f2bf(o[size_t(j)]);
    };
    const uint16_t sentinel = 0x7FC1;
    auto run_on = [&](const tqllm_cuda::MoeCpuLink & lk, cudaStream_t s, int l, const int * dids, int n, __nv_bfloat16 * out) {
        tqllm_cuda::moe_cpu_post(dids, n, K, K, d_slot, l, d_x + 0, H, lk, s);
        tqllm_cuda::moe_cpu_wait(lk, out, H, s);
    };
    auto run = [&](cudaStream_t s, int l, const int * dids, int n, __nv_bfloat16 * out) { run_on(link, s, l, dids, n, out); };
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::vector<uint16_t> fill(size_t(N) * K * H, sentinel), got(fill.size()), y;
    for (const auto * lk : {&link_copy, &link}) {
        const char * name = lk == &link ? "in-place (K4/K5/K6)" : "GGUF copy";
        for (int l = 0; l < layers; ++l) {
            CK(cudaMemcpy(d_out, fill.data(), fill.size() * 2, cudaMemcpyHostToDevice));
            run_on(*lk, s, l, d_ids, N, d_out);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost));
            for (int a = 0; a < N * K; ++a) {
                const int e = ids[size_t(a)], t = a / K;
                const uint16_t * r = got.data() + size_t(a) * H;
                if (slot[size_t(e)] < 0) {
                    for (int j = 0; j < H; ++j) if (r[j] != sentinel) { std::fprintf(stderr, "FAIL %s layer %d: GPU row %d written\n", name, l, a); ++fails; break; }
                    continue;
                }
                reference(l, slot[size_t(e)], t, y);
                if (std::memcmp(r, y.data(), size_t(H) * 2)) { std::fprintf(stderr, "FAIL %s layer %d assignment %d: rows differ from the GGUF-layout reference\n", name, l, a); ++fails; }
            }
            // one token per job: the same rows (x rows are taken from row 0, so shift the token's ids into a one-token step)
            for (int t = 0; t < N; ++t) {
                std::vector<__half> xt(x.begin() + long(t) * H, x.begin() + long(t + 1) * H);
                CK(cudaMemcpy(d_x, xt.data(), size_t(H) * 2, cudaMemcpyHostToDevice));
                std::vector<uint16_t> one(size_t(K) * H, sentinel), g1(one.size());
                CK(cudaMemcpy(d_out, one.data(), one.size() * 2, cudaMemcpyHostToDevice));
                run_on(*lk, s, l, d_ids + t * K, 1, d_out);
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(g1.data(), d_out, g1.size() * 2, cudaMemcpyDeviceToHost));
                for (int k = 0; k < K; ++k)
                    if (slot[size_t(ids[size_t(t * K + k)])] >= 0 &&
                        std::memcmp(g1.data() + size_t(k) * H, got.data() + size_t(t * K + k) * H, size_t(H) * 2)) {
                        std::fprintf(stderr, "FAIL %s layer %d token %d: alone differs from in a step of %d\n", name, l, t, N); ++fails;
                    }
            }
            CK(cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
        }
    }
    CK(cudaDeviceSynchronize());  // the host-to-device copies above may still be in flight; the graph runs on another stream
    tqllm::MoeCpuPool & pool = inplace;
    // a captured graph of 40 layer jobs (alternating layers), replayed 50 times: every replay's rows equal the first's
    cudaGraph_t g;
    cudaGraphExec_t ge;
    std::vector<__nv_bfloat16 *> outs(40);
    for (auto & o : outs) CK(cudaMalloc(&o, size_t(N) * K * H * 2));
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 40; ++i) run(s, i % 2, d_ids, N, outs[size_t(i)]);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    std::vector<std::vector<uint16_t>> first(40, std::vector<uint16_t>(fill.size()));
    const uint64_t jobs0 = pool.jobs();
    for (int r = 0; r < 50; ++r) {
        for (auto & o : outs) CK(cudaMemcpyAsync(o, fill.data(), fill.size() * 2, cudaMemcpyHostToDevice, s));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        for (int i = 0; i < 40; ++i) {
            std::vector<uint16_t> h(fill.size());
            CK(cudaMemcpy(h.data(), outs[size_t(i)], h.size() * 2, cudaMemcpyDeviceToHost));
            if (r == 0) first[size_t(i)] = h;
            else if (h != first[size_t(i)]) { std::fprintf(stderr, "FAIL replay %d job %d differs\n", r, i); ++fails; r = 50; break; }
        }
    }
    std::printf("graph: %llu jobs answered\n", (unsigned long long)(pool.jobs() - jobs0));
    if (pool.jobs() - jobs0 != 2000) { std::fprintf(stderr, "FAIL expected 2000 jobs\n"); ++fails; }
    for (void * p : blocks) cudaFreeHost(p);
    if (fails) return 1;
    std::puts("moe_cpu_pool: ok");
    return 0;
}
