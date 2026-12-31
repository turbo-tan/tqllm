#include "moe_kernels.cuh"
#include "kv_dense.cuh"
#include "models/qwen/qwen4exp/qwen4exp_kernels.cuh"
// Declares tqllm_cuda::iq3_matvec_bf16, used below as the decode reference for GGUF 21.
// The target's include dir is ${CMAKE_CURRENT_SOURCE_DIR}/kernels, so a bare name resolves.
#include "quant_kernels.cuh"
#include "weight_format.hpp"
#include "moe.hpp"
#include "device_caps.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

static void ck(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<class T> struct Device {
    T * p = nullptr;
    explicit Device(size_t n) { ck(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    void put(const std::vector<T> & v) { ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) const {
        std::vector<T> v(n);
        ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
static void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }

static void route_test() {
    const int h = 256, e = 256, k = 8, n = 5;
    std::vector<float> w(e * h), shared(h);
    std::vector<__half> x(n * h);
    for (int j = 0; j < h; ++j) {
        shared[j] = std::sin(float(j)) * .02f;
        for (int t = 0; t < n; ++t) x[t * h + j] = __float2half(std::cos(float(j + t)));
        for (int r = 0; r < e; ++r) w[r * h + j] = std::sin(float(j * 3 + r * 5)) * .02f;
    }
    Device<float> dw(w.size()), ds(h), logits(n * (e + 1)), weights(n * k), sw(n);
    Device<__half> dx(x.size());
    Device<int> ids(n * k);
    dw.put(w); ds.put(shared); dx.put(x);
    tqllm_cuda::moe_router(dw.p, ds.p, dx.p, logits.p, h, e, n, nullptr);
    auto got = logits.get(n * (e + 1));
    for (int t = 0; t < n; ++t) for (int r = 0; r <= e; ++r) {
        double ref = 0.;
        for (int j = 0; j < h; ++j) ref += double(r == e ? shared[j] : w[r * h + j]) * __half2float(x[t * h + j]);
        require(std::abs(got[t * (e + 1) + r] - ref) < 3e-6, "F32 router dot differs from reference");
    }
    // A verify block routes n tokens in one launch (one block per router row); every logit must equal the single-token
    // launch bit for bit, or a spec step's routing could differ from plain decode.
    {
        const int h2 = 2048, n2 = 19;  // Qwen3.6-35B-A3B width; 19 tokens: two full groups of 8 and a partial one
        std::vector<float> w2(size_t(e) * h2), s2(h2);
        std::vector<__half> x2(size_t(n2) * h2);
        for (int j = 0; j < h2; ++j) {
            s2[j] = std::sin(float(j) * .7f) * .03f;
            for (int t = 0; t < n2; ++t) x2[size_t(t) * h2 + j] = __float2half(std::cos(float(j * 13 + t * 7)) * 1.7f);
            for (int r = 0; r < e; ++r) w2[size_t(r) * h2 + j] = std::sin(float(j * 3 + r * 11)) * .05f;
        }
        Device<float> dw2(w2.size()), ds2(h2), all(size_t(n2) * (e + 1)), one(size_t(e) + 1);
        Device<__half> dx2(x2.size());
        dw2.put(w2); ds2.put(s2); dx2.put(x2);
        tqllm_cuda::moe_router(dw2.p, ds2.p, dx2.p, all.p, h2, e, n2, nullptr);
        const auto multi = all.get(size_t(n2) * (e + 1));
        for (int t = 0; t < n2; ++t) {
            tqllm_cuda::moe_router(dw2.p, ds2.p, dx2.p + size_t(t) * h2, one.p, h2, e, 1, nullptr);
            const auto single = one.get(size_t(e) + 1);
            require(std::memcmp(single.data(), multi.data() + size_t(t) * (e + 1), single.size() * sizeof(float)) == 0,
                    "multi-token router logits differ from the single-token launch");
        }
    }
    // Ties, extreme finite logits, near-equal logits (1-ULP apart where quotients can tie), and nontrivial ordinary rows.
    for (int r = 0; r < e; ++r) got[r] = 0.f;
    for (int r = 0; r < e; ++r) got[e + 1 + r] = r == 99 ? 10000.f : -10000.f;
    for (int r = 0; r < e; ++r) got[2 * (e + 1) + r] = 1.0f;
    got[2 * (e + 1) + 7] = std::nextafter(1.0f, 2.0f);
    got[2 * (e + 1) + 73] = std::nextafter(1.0f, 2.0f);
    got[2 * (e + 1) + 199] = std::nextafter(got[2 * (e + 1) + 7], 2.0f);
    for (int t = 3; t < n; ++t) for (int r = 0; r < e; ++r)
        got[t * (e + 1) + r] = .75f * std::sin(float(r * 3 + t)) + .017f * r;
    logits.put(got);
    tqllm_cuda::moe_topk(logits.p, ids.p, weights.p, sw.p, e, k, n, 1.3f, nullptr);
    const auto gi = ids.get(n * k); const auto gw = weights.get(n * k); const auto gs = sw.get(n);
    tqllm::MoeConfig cfg;
    cfg.n_expert = e; cfg.n_expert_used = k; cfg.gating = tqllm::MoeGating::Softmax;
    cfg.norm_weights = true; cfg.weight_scale = 1.3f;
    for (int t = 0; t < n; ++t) {
        auto ref = tqllm::moe_route(cfg, got.data() + t * (e + 1), nullptr);
        for (int j = 0; j < k; ++j) {
            if (gi[t * k + j] != ref.ids[j])
                std::fprintf(stderr, "route t=%d slot=%d gpu=%d cpu=%d wgpu=%g wcpu=%g\n", t, j, gi[t*k+j], ref.ids[j], gw[t*k+j], ref.weights[j]);
            require(gi[t * k + j] == ref.ids[j], "top-k ID differs from CPU reference");
            require(std::abs(gw[t * k + j] - ref.weights[j]) < 3e-6, "normalized weight differs");
        }
        require(std::abs(gs[t] - tqllm::moe_sigmoid(got[t * (e + 1) + e])) < 3e-6, "shared gate differs");
    }
    std::puts("F32 router + softmax/top-k/normalization/shared sigmoid: PASS");
}

// Every GGUF type whose runtime format now has grouped-expert support, so the identity suite
// covers the whole u4h family instead of only the three formats that were wired first.
//   bytes        = encoded size of one block (src/core/gguf.cpp gguf_block_layout)
//   scale_off    = half-scale offset(s) inside the block that the loader memcpys; the generator
//                  writes a varying non-zero scale there (never 0 -> no inf/nan reciprocals)
//   clamp        = byte range the loader uses as a divisor/table index, forced to 1..32
//                  (Q6_K only; matches the pre-existing generator)
//   legacy_iq3   = GGUF 21: take the decode reference from the legacy dense kernel, because
//                  Iq3::matvec() picks Split16 at short k and no grouped Split16 exists.
struct FmtSpec {
    unsigned type;
    const char * name;
    int bytes;
    int clamp_lo, clamp_hi;   // 0,0 = no clamp
    bool legacy_iq3;
};

static const FmtSpec kSpecs[] = {
    { 2u, "Q4_0->U4h",   18,  0,   0,  false},
    { 8u, "Q8_0->I8h",   34,  0,   0,  false},
    {10u, "Q2_K->Udq",   84,  0,   0,  false},
    {11u, "Q3_K->K3",   110,  0,   0,  false},
    {12u, "Q4_K->K4",   144,  0,   0,  false},
    {13u, "Q5_K->K5",   176,  0,   0,  false},
    {14u, "Q6_K->K6",   210, 192, 208, false},
    {16u, "IQ2_XXS->Udq", 66, 0,   0,  false},
    {17u, "IQ2_XS->Udq",  74, 0,   0,  false},
    {18u, "IQ3_XXS->Iq3x",98, 0,   0,  false},
    {19u, "IQ1_S->Udq",   50, 0,   0,  false},
    {20u, "IQ4_NL->Iq4l", 18, 0,   0,  false},
    {21u, "IQ3_S->Iq3",  110, 0,   0,  true },
    {22u, "IQ2_S->Udq",   82, 0,   0,  false},
    {23u, "IQ4_XS->Iq4n",136, 0,   0,  false},
    {29u, "IQ1_M->Udq",   56, 0,   0,  false},
};
// blocks per 256-column row: Q4_0, Q8_0 and IQ4_NL blocks hold 32 weights, the others 256
static int row_blocks(unsigned type) { return type == 2u || type == 8u || type == 20u ? 8 : 1; }
static const FmtSpec & spec_of(unsigned type) {
    for (const auto & sp : kSpecs) if (sp.type == type) return sp;
    throw std::runtime_error("grouped_test: type not in kSpecs");
}

static void grouped_test(unsigned type, int n, bool per_expert, bool use_gemm = false) {
    const FmtSpec & sp = spec_of(type);
    const int e = 4, rows = 19, cols = 256, k = 3, bytes = sp.bytes;
    std::mt19937 gen(71 + type);
    std::vector<char> raw(size_t(e) * rows * row_blocks(type) * bytes);
    for (size_t b = 0; b < raw.size() / bytes; ++b) {
        for (int j = 0; j < bytes; ++j) raw[b * bytes + j] = char(gen() % 256);
        // Varying non-zero scale so no loader takes a zero/inf reciprocal, and so Q4_0's
        // 128-group test (memcmp of 4 consecutive block scales) stays false -> U4h, not W4S.
        // BOTH fp16 scale slots (offset 0 and offset 2) get a valid positive value: several
        // K-quant blocks carry a second fp16 there (Q6_K's dmin, and the K/IQ superblock
        // dmin), and random bytes in an fp16 field can land on Inf/NaN, which would fail the
        // identity check for a reason unrelated to the grouped path. Bit-identity does not
        // depend on the data values, so overwriting payload bytes here is harmless.
        const __half d = __float2half(.001f * (1 + b % 7));
        std::memcpy(raw.data() + b * bytes, &d, 2);
        std::memcpy(raw.data() + b * bytes + 2, &d, 2);
        if (sp.clamp_hi > sp.clamp_lo) {
            std::memcpy(raw.data() + b * bytes + 208, &d, 2);
            for (int j = sp.clamp_lo; j < sp.clamp_hi; ++j) raw[b * bytes + j] = char(1 + gen() % 32);
        }
    }
    std::vector<void *> allocations;
    tqllm::Upload upload = [&](const void * h, size_t bytes) {
        void * p = nullptr; ck(cudaMalloc(&p, bytes)); ck(cudaMemcpy(p, h, bytes, cudaMemcpyHostToDevice));
        allocations.push_back(p); return static_cast<const void *>(p);
    };
    const auto m = tqllm::weight_format(type)->load(raw, e * rows, cols, upload, nullptr);
    const int nx = per_expert ? n * k : n;
    std::vector<__half> x(nx * cols);
    for (auto & v : x) v = __float2half(float(int(gen() % 101) - 50) / 100.f);
    std::vector<int> ids(n * k);
    for (int t = 0; t < n; ++t) for (int s = 0; s < k; ++s) ids[t * k + s] = (use_gemm ? s : t + s) % e;
    Device<__half> dx(x.size()); dx.put(x);
    Device<int> di(ids.size()); di.put(ids);
    Device<int> counts(e), groups(e * n);
    Device<__nv_bfloat16> out(n * k * rows), ref(n * k * rows);
    cudaStream_t stream = cudaStreamPerThread;
    // Device IDs must remain device-side and valid during CUDA graph replay.
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    if (use_gemm) {
        tqllm_cuda::moe_group(di.p, counts.p, groups.p, e, n, k, stream);
        require(m.fmt->expert_gemm(m, dx.p, out.p, rows, counts.p, groups.p, n, e, k, per_expert, stream),
                "format does not support grouped GEMM");
    } else m.fmt->expert_matvec(m, dx.p, out.p, rows, di.p, n, k, per_expert, stream);
    cudaGraph_t graph; cudaGraphExec_t exec;
    ck(cudaStreamEndCapture(stream, &graph));
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    ck(cudaGraphLaunch(exec, stream)); ck(cudaStreamSynchronize(stream));
    if (use_gemm) {
        const auto gc = counts.get(e), gg = groups.get(e * n);
        std::vector<int> seen(n * k, 0);
        for (int expert = 0; expert < e; ++expert) {
            require(gc[expert] >= 0 && gc[expert] <= n, "expert assignment count exceeds capacity");
            if (!gc[expert]) continue;
            std::vector<__half> gathered(gc[expert] * cols);
            for (int c = 0; c < gc[expert]; ++c) {
                const int g = gg[expert * n + c];
                require(g >= 0 && g < n * k && ids[g] == expert, "invalid grouped assignment");
                ++seen[g];
                const int input_col = per_expert ? g : g / k;
                std::copy_n(x.data() + input_col * cols, cols, gathered.data() + c * cols);
            }
            Device<__half> gathered_device(gathered.size()); gathered_device.put(gathered);
            Device<__nv_bfloat16> expected(gc[expert] * rows);
            auto v = m; v.rows = rows;
            v.p = static_cast<const char *>(m.p) + size_t(expert) * rows * m.fmt->row_bytes(cols);
            v.aux = static_cast<const char *>(m.aux) + size_t(expert) * rows * m.fmt->aux_row_bytes(cols);
            require(m.fmt->gemm(v, gathered_device.p, expected.p, gc[expert], stream), "dense GEMM reference missing");
            for (int c = 0; c < gc[expert]; ++c)
                ck(cudaMemcpyAsync(ref.p + gg[expert * n + c] * rows, expected.p + c * rows,
                                    rows * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            ck(cudaStreamSynchronize(stream));
        }
        require(std::all_of(seen.begin(), seen.end(), [](int v) { return v == 1; }), "lost or duplicated assignment");
    } else {
    for (int t = 0; t < n; ++t) for (int s = 0; s < k; ++s) {
        auto v = m;
        v.rows = rows;
        v.p = static_cast<const char *>(m.p) + size_t(ids[t * k + s]) * rows * m.fmt->row_bytes(cols);
        v.aux = static_cast<const char *>(m.aux) + size_t(ids[t * k + s]) * rows * m.fmt->aux_row_bytes(cols);
        if (sp.legacy_iq3 && tqllm::has_mma_m16n8()) {  // Volta: the format's matvec is the same Volta kernel family
            // Iq3::matvec() would pick Split16 here (short k), which has no grouped variant;
            // the grouped path IS the legacy u4h kernel, so reference against legacy dense to
            // keep the assertion bit-exact rather than toleranced.
            tqllm_cuda::iq3_matvec_bf16(static_cast<const uint8_t *>(v.p),
                                        static_cast<const uint8_t *>(v.aux),
                                        dx.p + size_t(per_expert ? t * k + s : t) * cols,
                                        ref.p + size_t(t * k + s) * rows, rows, cols, 1, stream);
        } else {
            m.fmt->matvec(v, dx.p + size_t(per_expert ? t * k + s : t) * cols,
                          ref.p + size_t(t * k + s) * rows, 1, stream);
        }
    }
    }
    ck(cudaStreamSynchronize(stream));
    const auto y = out.get(n * k * rows), yr = ref.get(n * k * rows);
    require(std::memcmp(y.data(), yr.data(), y.size() * 2) == 0, "grouped expert differs from row-sliced reference");
    ck(cudaGraphExecDestroy(exec)); ck(cudaGraphDestroy(graph));
    for (void * p : allocations) ck(cudaFree(p));
    std::printf("GGUF %2u (%s) grouped %s n=%d per_expert=%d graph replay + tail rows: bit-identical%s\n", sp.type,
                sp.name, use_gemm ? "GEMM" : "matvec", n, per_expert, sp.legacy_iq3 ? " (vs legacy dense)" : "");
}

// gate + up in one launch (expert_matvec2) against two expert_matvec calls: bit-identical
static void pair_test(unsigned type, int n) {
    const FmtSpec & sp = spec_of(type);
    const int e = 4, rows = 19, cols = 256, k = 3, bytes = sp.bytes;
    std::mt19937 gen(97 + type);
    std::vector<void *> allocations;
    tqllm::Upload upload = [&](const void * h, size_t nbytes) {
        void * p = nullptr; ck(cudaMalloc(&p, nbytes)); ck(cudaMemcpy(p, h, nbytes, cudaMemcpyHostToDevice));
        allocations.push_back(p); return static_cast<const void *>(p);
    };
    auto make = [&] {
        std::vector<char> raw(size_t(e) * rows * row_blocks(type) * bytes);
        for (size_t b = 0; b < raw.size() / bytes; ++b) {
            for (int j = 0; j < bytes; ++j) raw[b * bytes + j] = char(gen() % 256);
            const __half d = __float2half(.001f * (1 + b % 7));
            std::memcpy(raw.data() + b * bytes, &d, 2);
            std::memcpy(raw.data() + b * bytes + 2, &d, 2);
            if (sp.clamp_hi > sp.clamp_lo) {
                std::memcpy(raw.data() + b * bytes + 208, &d, 2);
                for (int j = sp.clamp_lo; j < sp.clamp_hi; ++j) raw[b * bytes + j] = char(1 + gen() % 32);
            }
        }
        return tqllm::weight_format(type)->load(raw, e * rows, cols, upload, nullptr);
    };
    const auto a = make(), b = make();
    if (a.fmt->u4h_id() < 0 || a.fmt != b.fmt) {
        for (void * p : allocations) ck(cudaFree(p));
        return;
    }
    std::vector<__half> x(size_t(n) * cols);
    for (auto & v : x) v = __float2half(float(int(gen() % 101) - 50) / 100.f);
    std::vector<int> ids(n * k);
    for (int t = 0; t < n; ++t) for (int s = 0; s < k; ++s) ids[t * k + s] = (t + 2 * s) % e;
    Device<__half> dx(x.size()); dx.put(x);
    Device<int> di(ids.size()); di.put(ids);
    Device<__nv_bfloat16> ya(n * k * rows), yb(n * k * rows), ra(n * k * rows), rb(n * k * rows);
    cudaStream_t stream = cudaStreamPerThread;
    a.fmt->expert_matvec2(a, b, dx.p, ya.p, yb.p, rows, di.p, n, k, stream);
    a.fmt->expert_matvec(a, dx.p, ra.p, rows, di.p, n, k, false, stream);
    b.fmt->expert_matvec(b, dx.p, rb.p, rows, di.p, n, k, false, stream);
    ck(cudaStreamSynchronize(stream));
    const auto y1 = ya.get(n * k * rows), y2 = yb.get(n * k * rows), r1 = ra.get(n * k * rows), r2 = rb.get(n * k * rows);
    require(std::memcmp(y1.data(), r1.data(), y1.size() * 2) == 0, "paired expert (gate) differs from expert_matvec");
    require(std::memcmp(y2.data(), r2.data(), y2.size() * 2) == 0, "paired expert (up) differs from expert_matvec");

    for (void * p : allocations) ck(cudaFree(p));
    std::printf("GGUF %2u (%s) paired gate + up n=%d: bit-identical\n", sp.type, sp.name, n);
}

static void attention_group_test() {
    const int h = 16, kh = 2, dim = 256, n = 8, context = 64, start = 13, split = 1;
    std::mt19937 rng(123);
    std::vector<__nv_bfloat16> q(n * h * dim), k(context * kh * dim), v(k.size());
    for (auto * vec : {&q, &k, &v}) for (auto & x : *vec)
        x = __float2bfloat16(float(int(rng() % 101) - 50) / 100.f);
    Device<__nv_bfloat16> dq(q.size()), dk(k.size()), dv(v.size()), dy(q.size()), ref(q.size());
    Device<float> part(tqllm_cuda::attention_mq_partial_floats(h, n, split));
    Device<int> pos(1); pos.put({start + 1}); dq.put(q); dk.put(k); dv.put(v);
    tqllm_cuda::attention_mq256(dq.p, dk.p, dv.p, dy.p, part.p, pos.p, n, h, kh, 1.f / 16.f, split, nullptr);
    for (int off = 0; off < n; ++off)
        tqllm_cuda::attention_mq256(dq.p + off * h * dim, dk.p, dv.p, ref.p + off * h * dim, part.p, pos.p,
                                   1, h, kh, 1.f / 16.f, split, nullptr, off);
    const auto y = dy.get(q.size()), r = ref.get(q.size());
    require(std::memcmp(y.data(), r.data(), y.size() * 2) == 0,
            "group-8 attention batch differs from sequential queries");
    std::puts("Group-8 attention verify(8) vs sequential queries: bit-identical");
}

static void combine_test() {
    const int h = 19, n = 3, k = 4, count = h * n;
    std::vector<__nv_bfloat16> r(count * k), sh(count), gate(count), up(count);
    std::vector<float> w(n * k), sw(n);
    for (int t = 0; t < n; ++t) {
        sw[t] = .2f + .1f * t;
        for (int s = 0; s < k; ++s) w[t * k + s] = .1f + .03f * s;
    }
    for (size_t i = 0; i < r.size(); ++i) r[i] = __float2bfloat16(float(int(i % 23) - 11) / 7.f);
    for (int i = 0; i < count; ++i) {
        sh[i] = __float2bfloat16(float(i) / 17.f);
        gate[i] = __float2bfloat16(float(i - 25) / 5.f);
        up[i] = __float2bfloat16(float(i - 16) / 7.f);
    }
    Device<__nv_bfloat16> dr(r.size()), ds(sh.size()), dg(count), du(count), out(count);
    Device<float> dw(w.size()), dsw(sw.size()); Device<__half> act(count);
    dr.put(r); ds.put(sh); dg.put(gate); du.put(up); dw.put(w); dsw.put(sw);
    tqllm_cuda::moe_sum(dr.p, ds.p, dw.p, dsw.p, out.p, h, k, n, nullptr);
    auto y = out.get(count);
    for (int i = 0; i < count; ++i) {
        const int t = i / h, j = i % h;
        float ref = 0.f;
        for (int s = 0; s < k; ++s) ref += w[t * k + s] * __bfloat162float(r[(t * k + s) * h + j]);
        ref += sw[t] * __bfloat162float(sh[i]);
        require(std::abs(__bfloat162float(y[i]) - ref) < .008f, "expert/shared combination differs");
    }
    tqllm_cuda::moe_swiglu(dg.p, du.p, act.p, count, nullptr);
    const auto a = act.get(count);
    for (int i = 0; i < count; ++i) {
        const float g = __bfloat162float(gate[i]), u = __bfloat162float(up[i]);
        const auto ref = __float2bfloat16(g / (1.f + std::exp(-g)) * u);
        require(std::abs(__half2float(a[i]) - __bfloat162float(ref)) < .002f, "SwiGLU differs");
    }
    std::puts("SwiGLU + weighted routed/shared combination: PASS");
}
// Hot / cold split (experts of one layer partly in VRAM, partly in host memory): one launch per set over the split ids
// must equal the single launch over all experts, bit for bit, for decode matvec and prefill GEMM.
static void split_test(unsigned type, int n, bool per_expert, bool use_gemm, const std::vector<int> & cold = {1, 3, 4}) {
    const FmtSpec & sp = spec_of(type);
    const int e = 6, rows = 19, cols = 256, k = 3, bytes = sp.bytes, eb = rows * row_blocks(type) * bytes;
    std::mt19937 gen(97 + type);
    std::vector<char> raw(size_t(e) * eb);
    for (size_t b = 0; b < raw.size() / bytes; ++b) {
        for (int j = 0; j < bytes; ++j) raw[b * bytes + j] = char(gen() % 256);
        const __half d = __float2half(.001f * (1 + b % 7));
        std::memcpy(raw.data() + b * bytes, &d, 2);
        std::memcpy(raw.data() + b * bytes + 2, &d, 2);
        if (sp.clamp_hi > sp.clamp_lo) {
            std::memcpy(raw.data() + b * bytes + 208, &d, 2);
            for (int j = sp.clamp_lo; j < sp.clamp_hi; ++j) raw[b * bytes + j] = char(1 + gen() % 32);
        }
    }
    std::vector<int> hot;  // the experts not in cold; a set may be smaller than k (a layer with few cold experts)
    for (int i = 0; i < e; ++i) if (std::find(cold.begin(), cold.end(), i) == cold.end()) hot.push_back(i);
    std::vector<int> hot_slot(e, -1), cold_slot(e, -1);
    std::vector<char> raw_hot, raw_cold;
    for (size_t i = 0; i < hot.size(); ++i) { hot_slot[hot[i]] = int(i); raw_hot.insert(raw_hot.end(), raw.begin() + hot[i] * eb, raw.begin() + (hot[i] + 1) * eb); }
    for (size_t i = 0; i < cold.size(); ++i) { cold_slot[cold[i]] = int(i); raw_cold.insert(raw_cold.end(), raw.begin() + cold[i] * eb, raw.begin() + (cold[i] + 1) * eb); }
    std::vector<void *> allocations;
    tqllm::Upload upload = [&](const void * h, size_t b) {
        void * p = nullptr; ck(cudaMalloc(&p, b)); ck(cudaMemcpy(p, h, b, cudaMemcpyHostToDevice));
        allocations.push_back(p); return static_cast<const void *>(p);
    };
    const auto * wf = tqllm::weight_format(type);
    const auto m = wf->load(raw, e * rows, cols, upload, nullptr);
    const auto mh = wf->load(raw_hot, int(hot.size()) * rows, cols, upload, nullptr);
    const auto mc = wf->load(raw_cold, int(cold.size()) * rows, cols, upload, nullptr);
    const int nx = per_expert ? n * k : n;
    std::vector<__half> x(nx * cols);
    for (auto & v : x) v = __float2half(float(int(gen() % 101) - 50) / 100.f);
    std::vector<int> ids(n * k);
    for (int t = 0; t < n; ++t) {  // k distinct experts per token
        std::vector<int> pick(e); for (int i = 0; i < e; ++i) pick[i] = i;
        std::shuffle(pick.begin(), pick.end(), gen);
        for (int s = 0; s < k; ++s) ids[t * k + s] = pick[s];
    }
    Device<__half> dx(x.size()); dx.put(x);
    Device<int> di(ids.size()), dhs(e), dcs(e), dh(ids.size()), dc(ids.size());
    di.put(ids); dhs.put(hot_slot); dcs.put(cold_slot);
    Device<int> counts(e), groups(e * n), counts2(e), groups2(e * n);
    Device<__nv_bfloat16> ref(n * k * rows), out(n * k * rows);
    cudaStream_t stream = cudaStreamPerThread;
    auto launch = [&](const tqllm::Mat & mm, const int * id, int experts, int * cn, int * gr, __nv_bfloat16 * y) {
        if (use_gemm) {
            tqllm_cuda::moe_group(id, cn, gr, experts, n, k, stream);
            require(mm.fmt->expert_gemm(mm, dx.p, y, rows, cn, gr, n, experts, k, per_expert, stream), "no grouped GEMM");
        } else mm.fmt->expert_matvec(mm, dx.p, y, rows, id, n, k, per_expert, stream);
    };
    launch(m, di.p, e, counts.p, groups.p, ref.p);
    tqllm_cuda::moe_split_ids(di.p, dhs.p, dcs.p, dh.p, dc.p, n * k, stream);
    launch(mh, dh.p, int(hot.size()), counts.p, groups.p, out.p);
    launch(mc, dc.p, int(cold.size()), counts2.p, groups2.p, out.p);
    ck(cudaStreamSynchronize(stream));
    const auto y = out.get(n * k * rows), yr = ref.get(n * k * rows);
    if (std::memcmp(y.data(), yr.data(), y.size() * 2) != 0) {
        size_t i = 0; while (std::memcmp(&y[i], &yr[i], 2) == 0) ++i;
        ck(cudaGetLastError());
        const auto hh = dh.get(n * k), cc = dc.get(n * k);
        for (int q = 0; q < n * k; ++q) {
            int bad = 0; for (int r = 0; r < rows; ++r) bad += std::memcmp(&y[q * rows + r], &yr[q * rows + r], 2) != 0;
            std::fprintf(stderr, "split: assignment %d expert %d hot %d cold %d: %d of %d rows differ, row0 %g vs %g\n", q, ids[q], hh[q], cc[q], bad, rows,
                         __bfloat162float(y[q * rows]), __bfloat162float(yr[q * rows]));
        }
        std::fprintf(stderr, "split: type %u formats %s / %s / %s, first difference at %zu (assignment %zu row %zu): %g vs %g\n", type,
                     m.fmt->name(), mh.fmt->name(), mc.fmt->name(), i, i / rows, i % rows,
                     __bfloat162float(y[i]), __bfloat162float(yr[i]));
        throw std::runtime_error("hot / cold split differs from the single launch");
    }

    for (void * p : allocations) ck(cudaFree(p));
    std::printf("GGUF %2u (%s) hot/cold split %s n=%d per_expert=%d cold=%zu: bit-identical\n", sp.type, sp.name,
                use_gemm ? "GEMM" : "matvec", n, per_expert, cold.size());
}

// --moe-host-mb decode overlap: hot gate+up (paired) on one stream, cold gate+up (paired) on a second stream into the
// same outputs, then down the same way; equals one unsplit paired launch + down (u4h-family kernels skip id -1).
static void overlap_test(unsigned type, int n) {
    const FmtSpec & sp = spec_of(type);
    const auto * wf = tqllm::weight_format(type);
    const int e = 6, k = 3, rows = 19, cols = 256, eb = rows * row_blocks(type) * sp.bytes;
    std::mt19937 gen(131 + type);
    auto weights = [&] {
        std::vector<char> raw(size_t(e) * eb);
        for (size_t b = 0; b < raw.size() / sp.bytes; ++b) {
            for (int j = 0; j < sp.bytes; ++j) raw[b * sp.bytes + j] = char(gen() % 256);
            const __half d = __float2half(.001f * (1 + b % 7));
            std::memcpy(raw.data() + b * sp.bytes, &d, 2);
            std::memcpy(raw.data() + b * sp.bytes + 2, &d, 2);
            if (sp.clamp_hi > sp.clamp_lo) {
                std::memcpy(raw.data() + b * sp.bytes + 208, &d, 2);
                for (int j = sp.clamp_lo; j < sp.clamp_hi; ++j) raw[b * sp.bytes + j] = char(1 + gen() % 32);
            }
        }
        return raw;
    };
    const auto rg = weights(), ru = weights();
    const std::vector<int> cold = {1, 4};
    std::vector<int> hot, hot_slot(e, -1), cold_slot(e, -1);
    for (int i = 0; i < e; ++i) if (std::find(cold.begin(), cold.end(), i) == cold.end()) hot.push_back(i);
    auto subset = [&](const std::vector<char> & raw, const std::vector<int> & set) {
        std::vector<char> o; for (int x : set) o.insert(o.end(), raw.begin() + x * eb, raw.begin() + (x + 1) * eb); return o;
    };
    for (size_t i = 0; i < hot.size(); ++i) hot_slot[hot[i]] = int(i);
    for (size_t i = 0; i < cold.size(); ++i) cold_slot[cold[i]] = int(i);
    std::vector<void *> allocations;
    tqllm::Upload upload = [&](const void * h, size_t b) {
        void * p = nullptr; ck(cudaMalloc(&p, b)); ck(cudaMemcpy(p, h, b, cudaMemcpyHostToDevice));
        allocations.push_back(p); return static_cast<const void *>(p);
    };
    const auto g = wf->load(rg, e * rows, cols, upload, nullptr), u = wf->load(ru, e * rows, cols, upload, nullptr);
    if (g.fmt->u4h_id() < 0) {  // the engine overlaps only u4h-family experts
        for (void * p : allocations) ck(cudaFree(p));
        std::printf("GGUF %2u (%s) overlap: not u4h-family, skipped\n", sp.type, sp.name);
        return;
    }
    const auto gh = wf->load(subset(rg, hot), int(hot.size()) * rows, cols, upload, nullptr);
    const auto uh = wf->load(subset(ru, hot), int(hot.size()) * rows, cols, upload, nullptr);
    const auto gc = wf->load(subset(rg, cold), int(cold.size()) * rows, cols, upload, nullptr);
    const auto uc = wf->load(subset(ru, cold), int(cold.size()) * rows, cols, upload, nullptr);
    std::vector<__half> x(n * cols);
    for (auto & v : x) v = __float2half(float(int(gen() % 101) - 50) / 100.f);
    std::vector<int> ids(n * k);
    for (int t = 0; t < n; ++t) {
        std::vector<int> pick(e); for (int i = 0; i < e; ++i) pick[i] = i;
        std::shuffle(pick.begin(), pick.end(), gen);
        for (int s2 = 0; s2 < k; ++s2) ids[t * k + s2] = pick[s2];
    }
    Device<__half> dx(x.size()); dx.put(x);
    Device<int> di(ids.size()), dhs(e), dcs(e), dh(ids.size()), dc(ids.size());
    di.put(ids); dhs.put(hot_slot); dcs.put(cold_slot);
    Device<__nv_bfloat16> rgo(n * k * rows), ruo(n * k * rows), og(n * k * rows), ou(n * k * rows);
    cudaStream_t s1, s2; ck(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking)); ck(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    cudaEvent_t fork, join; ck(cudaEventCreate(&fork)); ck(cudaEventCreate(&join));
    ck(cudaStreamSynchronize(cudaStreamPerThread));  // weights and inputs are copied on this stream
    g.fmt->expert_matvec2(g, u, dx.p, rgo.p, ruo.p, rows, di.p, n, k, s1);
    tqllm_cuda::moe_split_ids(di.p, dhs.p, dcs.p, dh.p, dc.p, n * k, s1);
    ck(cudaEventRecord(fork, s1)); ck(cudaStreamWaitEvent(s2, fork, 0));
    gc.fmt->expert_matvec2(gc, uc, dx.p, og.p, ou.p, rows, dc.p, n, k, s2);
    gh.fmt->expert_matvec2(gh, uh, dx.p, og.p, ou.p, rows, dh.p, n, k, s1);
    ck(cudaEventRecord(join, s2)); ck(cudaStreamWaitEvent(s1, join, 0));
    ck(cudaStreamSynchronize(s1));
    const auto a = og.get(n * k * rows), b = rgo.get(n * k * rows), c = ou.get(n * k * rows), d = ruo.get(n * k * rows);
    if (std::memcmp(a.data(), b.data(), a.size() * 2) || std::memcmp(c.data(), d.data(), c.size() * 2))
        throw std::runtime_error("overlapped hot / cold paired launch differs from the unsplit paired launch");
    ck(cudaStreamDestroy(s1)); ck(cudaStreamDestroy(s2)); ck(cudaEventDestroy(fork)); ck(cudaEventDestroy(join));
    for (void * p : allocations) ck(cudaFree(p));
    std::printf("GGUF %2u (%s) hot/cold paired gate+up on two streams n=%d: bit-identical\n", sp.type, sp.name, n);
}

// --moe-host-mb staging: routed cold experts copied (weights + scales) into per-assignment slots, then the unchanged expert
// kernels on the copy with stage ids == the direct launch on the cold set (bit-identical; the cold set in mapped host memory)
static void stage_test(unsigned type, int n) {
    const FmtSpec & sp = spec_of(type);
    const auto * wf = tqllm::weight_format(type);
    const int e = 5, k = 3, rows = 32, cols = 256, eb = rows * row_blocks(type) * sp.bytes;  // engine experts: 512 / 2048 rows
    std::mt19937 gen(211 + type);
    auto weights = [&] {
        std::vector<char> raw(size_t(e) * eb);
        for (size_t b = 0; b < raw.size() / sp.bytes; ++b) {
            for (int j = 0; j < sp.bytes; ++j) raw[b * sp.bytes + j] = char(gen() % 256);
            const __half d = __float2half(.001f * (1 + b % 7));
            std::memcpy(raw.data() + b * sp.bytes, &d, 2);
            std::memcpy(raw.data() + b * sp.bytes + 2, &d, 2);
            if (sp.clamp_hi > sp.clamp_lo) {
                std::memcpy(raw.data() + b * sp.bytes + 208, &d, 2);
                for (int j = sp.clamp_lo; j < sp.clamp_hi; ++j) raw[b * sp.bytes + j] = char(1 + gen() % 32);
            }
        }
        return raw;
    };
    const auto rg = weights(), ru = weights();
    std::vector<void *> dev, host;
    tqllm::Upload to_host = [&](const void * h, size_t b) {
        void * p = nullptr; ck(cudaHostAlloc(&p, b, cudaHostAllocMapped)); std::memcpy(p, h, b); host.push_back(p);
        void * d = nullptr; ck(cudaHostGetDevicePointer(&d, p, 0)); return static_cast<const void *>(d);
    };
    const auto g = wf->load(rg, e * rows, cols, to_host, nullptr), u = wf->load(ru, e * rows, cols, to_host, nullptr);
    if (g.fmt->u4h_id() < 0) {
        for (void * p : host) ck(cudaFreeHost(p));
        std::printf("GGUF %2u (%s) stage: not u4h-family, skipped\n", sp.type, sp.name);
        return;
    }
    const long long pb = (long long)rows * g.fmt->row_bytes(cols), ab = g.aux ? (long long)rows * g.fmt->aux_row_bytes(cols) : 0;
    if (pb % 16 || ab % 16) {
        for (void * p : host) ck(cudaFreeHost(p));
        std::printf("GGUF %2u (%s) stage: per-expert bytes not 16-byte multiples, engine reads directly\n", sp.type, sp.name);
        return;
    }
    std::vector<__half> x(n * cols);
    for (auto & v : x) v = __float2half(float(int(gen() % 101) - 50) / 100.f);
    std::vector<int> ids(n * k);  // cold ids: some assignments in the other set (-1)
    for (int t = 0; t < n; ++t) {
        std::vector<int> pick(e); for (int i = 0; i < e; ++i) pick[i] = i;
        std::shuffle(pick.begin(), pick.end(), gen);
        for (int s2 = 0; s2 < k; ++s2) ids[t * k + s2] = (t + s2) % 2 ? -1 : pick[s2];
    }
    for (int t = 1; t < n; ++t)  // tokens of a verify window share experts: each is staged once
        if (ids[0] >= 0 && ids[t * k + 1 - t % 2] < 0) ids[t * k + 1 - t % 2] = ids[0];
    const int slots = n * k;
    Device<__half> dx(x.size()); dx.put(x);
    Device<int> di(ids.size()), dsid(slots);
    di.put(ids);
    std::vector<Device<char>> stg;
    stg.reserve(4);  // Device frees in its destructor: no reallocation
    stg.emplace_back(size_t(pb) * slots); stg.emplace_back(size_t(pb) * slots);
    stg.emplace_back(size_t(std::max<long long>(ab, 16)) * slots); stg.emplace_back(size_t(std::max<long long>(ab, 16)) * slots);
    Device<__nv_bfloat16> rg_o(n * k * rows), ru_o(n * k * rows), sg_o(n * k * rows), su_o(n * k * rows);
    std::vector<__nv_bfloat16> zero(n * k * rows, __float2bfloat16(0.f));
    for (auto * d : {&rg_o, &ru_o, &sg_o, &su_o}) d->put(zero);
    g.fmt->expert_matvec2(g, u, dx.p, rg_o.p, ru_o.p, rows, di.p, n, k, nullptr);
    tqllm_cuda::MoeStageSpan spn[tqllm_cuda::kMoeStageSpans];
    int ns = 0;
    tqllm::Mat sg = g, su = u;
    spn[ns++] = {g.p, stg[0].p, pb}; sg.p = stg[0].p;
    spn[ns++] = {u.p, stg[1].p, pb}; su.p = stg[1].p;
    if (g.aux) { spn[ns++] = {g.aux, stg[2].p, ab}; sg.aux = stg[2].p; spn[ns++] = {u.aux, stg[3].p, ab}; su.aux = stg[3].p; }
    sg.rows = su.rows = rows * slots;
    tqllm_cuda::moe_stage(spn, ns, di.p, dsid.p, slots, nullptr);
    sg.fmt->expert_matvec2(sg, su, dx.p, sg_o.p, su_o.p, rows, dsid.p, n, k, nullptr);
    ck(cudaDeviceSynchronize());
    const auto a = sg_o.get(n * k * rows), b = rg_o.get(n * k * rows), c = su_o.get(n * k * rows), d = ru_o.get(n * k * rows);
    if (std::memcmp(a.data(), b.data(), a.size() * 2) || std::memcmp(c.data(), d.data(), c.size() * 2))
        throw std::runtime_error("staged cold experts differ from the direct launch");
    const auto sid = dsid.get(slots);
    for (int i = 0; i < slots; ++i) {
        int first = -1;
        for (int j = 0; j <= i && ids[i] >= 0; ++j) if (ids[j] == ids[i]) { first = j; break; }
        if (sid[i] != first) throw std::runtime_error("moe_stage: an expert routed twice in a window is staged twice");
    }
    for (void * p : host) ck(cudaFreeHost(p));
    std::printf("GGUF %2u (%s) staged cold experts (mapped host -> device) n=%d: bit-identical\n", sp.type, sp.name, n);
}

// --moe-cache-mb: a CLOCK cache of host experts over many routing steps (evictions included) feeds the unchanged expert
// kernels the same bytes: every step equals the direct launch on the host set, bit-identical
static void cache_test(unsigned type) {
    const FmtSpec & sp = spec_of(type);
    const auto * wf = tqllm::weight_format(type);
    const int e = 24, k = 3, n = 2, rows = 32, cols = 256, slots = 2 * n * k, eb = rows * row_blocks(type) * sp.bytes;
    std::mt19937 gen(307 + type);
    auto weights = [&] {
        std::vector<char> raw(size_t(e) * eb);
        for (size_t b = 0; b < raw.size() / sp.bytes; ++b) {
            for (int j = 0; j < sp.bytes; ++j) raw[b * sp.bytes + j] = char(gen() % 256);
            const __half d = __float2half(.001f * (1 + b % 7));
            std::memcpy(raw.data() + b * sp.bytes, &d, 2);
            std::memcpy(raw.data() + b * sp.bytes + 2, &d, 2);
            if (sp.clamp_hi > sp.clamp_lo) {
                std::memcpy(raw.data() + b * sp.bytes + 208, &d, 2);
                for (int j = sp.clamp_lo; j < sp.clamp_hi; ++j) raw[b * sp.bytes + j] = char(1 + gen() % 32);
            }
        }
        return raw;
    };
    const auto rg = weights(), ru = weights();
    std::vector<void *> host;
    tqllm::Upload to_host = [&](const void * h, size_t b) {
        void * p = nullptr; ck(cudaHostAlloc(&p, b, cudaHostAllocMapped)); std::memcpy(p, h, b); host.push_back(p);
        void * d = nullptr; ck(cudaHostGetDevicePointer(&d, p, 0)); return static_cast<const void *>(d);
    };
    const auto g = wf->load(rg, e * rows, cols, to_host, nullptr), u = wf->load(ru, e * rows, cols, to_host, nullptr);
    const long long pb = (long long)rows * g.fmt->row_bytes(cols), ab = g.aux ? (long long)rows * g.fmt->aux_row_bytes(cols) : 0;
    if (g.fmt->u4h_id() < 0 || pb % 16 || ab % 16) {
        for (void * p : host) ck(cudaFreeHost(p));
        std::printf("GGUF %2u (%s) cache: not cacheable, skipped\n", sp.type, sp.name);
        return;
    }
    std::vector<Device<char>> buf;
    buf.reserve(4);  // Device frees in its destructor: no reallocation
    for (int j = 0; j < 4; ++j) buf.emplace_back(size_t(std::max<long long>(j < 2 ? pb : ab, 16)) * slots);
    Device<int> key(slots), ref(slots), hand(1), table(e + 5), sid(n * k), fsrc(n * k), di(n * k);
    key.put(std::vector<int>(slots, -1)); ref.put(std::vector<int>(slots, 0)); hand.put({0}); table.put(std::vector<int>(e + 5, -1));
    Device<__half> dx(n * cols);
    Device<__nv_bfloat16> rg_o(n * k * rows), ru_o(n * k * rows), cg_o(n * k * rows), cu_o(n * k * rows);
    tqllm::Mat cg = g, cu = u;
    cg.p = buf[0].p; cu.p = buf[1].p;
    tqllm_cuda::MoeStageSpan spn[tqllm_cuda::kMoeStageSpans];
    int ns = 0;
    spn[ns++] = {g.p, buf[0].p, pb}; spn[ns++] = {u.p, buf[1].p, pb};
    if (g.aux) { spn[ns++] = {g.aux, buf[2].p, ab}; spn[ns++] = {u.aux, buf[3].p, ab}; cg.aux = buf[2].p; cu.aux = buf[3].p; }
    cg.rows = cu.rows = rows * slots;
    const std::vector<__nv_bfloat16> zero(n * k * rows, __float2bfloat16(0.f));
    int fills = 0;
    for (int step = 0; step < 40; ++step) {
        std::vector<__half> x(n * cols);
        for (auto & v : x) v = __float2half(float(int(gen() % 101) - 50) / 100.f);
        dx.put(x);
        std::vector<int> ids(n * k);
        for (int t = 0; t < n; ++t) {  // a skewed pick (a few experts recur), some assignments hot (-1)
            std::vector<int> pick(e); for (int i = 0; i < e; ++i) pick[i] = i;
            std::shuffle(pick.begin(), pick.begin() + 8, gen);
            if (gen() % 3 == 0) std::shuffle(pick.begin(), pick.end(), gen);
            for (int s2 = 0; s2 < k; ++s2) ids[t * k + s2] = (gen() % 4 == 0) ? -1 : pick[s2];
        }
        di.put(ids);
        for (auto * d : {&rg_o, &ru_o, &cg_o, &cu_o}) d->put(zero);
        g.fmt->expert_matvec2(g, u, dx.p, rg_o.p, ru_o.p, rows, di.p, n, k, nullptr);
        tqllm_cuda::moe_cache_lookup(di.p, n * k, 5, table.p, {key.p, ref.p, hand.p, slots}, sid.p, fsrc.p, nullptr);
        tqllm_cuda::moe_cache_fill(spn, ns, fsrc.p, sid.p, n * k, nullptr);
        cg.fmt->expert_matvec2(cg, cu, dx.p, cg_o.p, cu_o.p, rows, sid.p, n, k, nullptr);
        ck(cudaDeviceSynchronize());
        const auto f = fsrc.get(n * k);
        for (int v : f) fills += v >= 0;
        const auto a = cg_o.get(n * k * rows), b = rg_o.get(n * k * rows), c = cu_o.get(n * k * rows), d = ru_o.get(n * k * rows);
        if (std::memcmp(a.data(), b.data(), a.size() * 2) || std::memcmp(c.data(), d.data(), c.size() * 2))
            throw std::runtime_error("cached host experts differ from the direct launch at step " + std::to_string(step));
    }
    for (void * p : host) ck(cudaFreeHost(p));
    require(fills > slots, "cache test did not evict");
    std::printf("GGUF %2u (%s) host-expert cache, 40 steps, %d fills into %d slots: bit-identical\n", sp.type, sp.name, fills, slots);
}

// decode with the shared expert fused: ids widened to k + 1 per token (hot / cold maps, shared slot last) and the strided
// sum over [routed k | shared] rows == moe_sum with the shared rows apart, bit-identical
static void fused_shared_test() {
    const int e = 10, k = 3, n = 4, h = 64, extra = 7;
    std::mt19937 gen(401);
    std::vector<int> ids(n * k), hs(e), cs(e);
    for (int i = 0; i < e; ++i) hs[i] = i % 2 ? -1 : i / 2, cs[i] = i % 2 ? i / 2 : -1;
    for (auto & v : ids) v = int(gen() % e);
    Device<int> di(ids.size()), dh(e), dc(e), oh(n * (k + 1)), oc(n * (k + 1)), op(n * (k + 1));
    di.put(ids); dh.put(hs); dc.put(cs);
    tqllm_cuda::moe_extend_ids(di.p, dh.p, dc.p, oh.p, oc.p, k, n, extra, nullptr);
    tqllm_cuda::moe_extend_ids(di.p, nullptr, nullptr, op.p, nullptr, k, n, extra, nullptr);
    const auto a = oh.get(n * (k + 1)), b = oc.get(n * (k + 1)), c = op.get(n * (k + 1));
    for (int t = 0; t < n; ++t)
        for (int s2 = 0; s2 <= k; ++s2) {
            const int i = t * (k + 1) + s2, id = s2 < k ? ids[t * k + s2] : -1;
            require(a[i] == (s2 < k ? hs[id] : extra) && b[i] == (s2 < k ? cs[id] : -1) && c[i] == (s2 < k ? id : extra),
                    "moe_extend_ids: wrong mapping");
        }
    std::vector<__nv_bfloat16> rt(n * (k + 1) * h), sep(n * k * h), sh(n * h);
    std::vector<float> w(n * k), sw(n);
    for (auto & v : w) v = float(gen() % 1000) / 997.f;
    for (auto & v : sw) v = float(gen() % 1000) / 991.f;
    for (int t = 0; t < n; ++t)
        for (int s2 = 0; s2 <= k; ++s2)
            for (int j = 0; j < h; ++j) {
                const auto v = __float2bfloat16(float(int(gen() % 2001) - 1000) / 333.f);
                rt[(t * (k + 1) + s2) * h + j] = v;
                if (s2 < k) sep[(t * k + s2) * h + j] = v; else sh[t * h + j] = v;
            }
    Device<__nv_bfloat16> drt(rt.size()), dsep(sep.size()), dsh(sh.size()), o1(n * h), o2(n * h);
    Device<float> dw(w.size()), dsw(sw.size());
    drt.put(rt); dsep.put(sep); dsh.put(sh); dw.put(w); dsw.put(sw);
    tqllm_cuda::moe_sum(dsep.p, dsh.p, dw.p, dsw.p, o1.p, h, k, n, nullptr);
    tqllm_cuda::moe_sum_strided(drt.p, k + 1, drt.p + size_t(k) * h, (k + 1) * h, dw.p, dsw.p, o2.p, h, k, n, nullptr);
    const auto y1 = o1.get(n * h), y2 = o2.get(n * h);
    require(std::memcmp(y1.data(), y2.data(), y1.size() * 2) == 0, "moe_sum_strided differs from moe_sum");
    std::printf("fused shared expert: widened ids and strided sum == moe_sum, bit-identical\n");
}

// moe_skip_weights: skipped assignments get 0; without renorm the others are bit-identical, with renorm each token's sum
// is unchanged (top-k weights sum to the router scale)
static void skip_weights_test() {
    const int n = 3, k = 4;
    const std::vector<float> w = {.4f, .3f, .2f, .1f, .25f, .25f, .25f, .25f, .7f, .1f, .1f, .1f};
    const std::vector<int> m = {0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1};
    for (bool renorm : {false, true}) {
        Device<float> dw(w.size()); Device<int> dm(m.size()); dw.put(w); dm.put(m);
        tqllm_cuda::moe_skip_weights(dw.p, dm.p, n, k, renorm, nullptr);
        const auto o = dw.get(w.size());
        for (int t = 0; t < n; ++t) {
            float before = 0, after = 0, kept = 0;
            for (int i = 0; i < k; ++i) { before += w[t * k + i]; after += o[t * k + i]; if (!m[t * k + i]) kept += w[t * k + i]; }
            for (int i = 0; i < k; ++i) {
                const float v = o[t * k + i], x = w[t * k + i];
                if (m[t * k + i]) require(v == 0.f, "skip_weights: a skipped weight is not 0");
                else if (!renorm) require(std::memcmp(&v, &x, 4) == 0, "skip_weights: a kept weight changed without renorm");
                else require(std::fabs(v - x * before / kept) < 1e-6f, "skip_weights: renorm scale");
            }
            if (renorm) require(std::fabs(after - before) < 1e-6f, "skip_weights: renorm keeps the token's sum");
        }
    }
    std::printf("skip weights: zero (others bit-identical) and renorm (sum kept)\n");
}

static void nonfinite_and_route_fallback_test() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float pinf = std::numeric_limits<float>::infinity();
    for (int e : {64, 128}) {
        const int k = 4, h = 64, n = 3;
        const size_t ue = static_cast<size_t>(e), uk = static_cast<size_t>(k), uh = static_cast<size_t>(h),
                     un = static_cast<size_t>(n), unk = static_cast<size_t>(n * k);
        std::vector<int> slot_of(ue);
        for (int i = 0; i < e; ++i) slot_of[size_t(i)] = (i % 3 == 0) ? -1 : i * 2;
        // Row 0: all-NaN, row 1: all--Inf, row 2: mixed +Inf + finite
        std::vector<float> bad(un * (ue + 1u), qnan);
        for (int i = 0; i < e + 1; ++i) bad[(ue + 1u) + size_t(i)] = ninf;
        for (int i = 0; i < e + 1; ++i) bad[size_t(2) * (ue + 1u) + size_t(i)] = float(i % 7) - 3.f;
        bad[size_t(2) * (ue + 1u) + 5u] = pinf;
        bad[size_t(2) * (ue + 1u) + 19u] = pinf;
        Device<float> d_bad(bad.size()), d_w(unk), d_sw(un);
        Device<int> d_so(ue), d_ids(unk), d_sl(unk);
        d_bad.put(bad); d_so.put(slot_of);
        auto check_safe = [&](const char *, const std::vector<int> & gi, const std::vector<float> & gw,
                              const std::vector<int> * gsl, int cnt) {
            for (int i = 0; i < cnt; ++i) {
                require(gi[size_t(i)] >= 0 && gi[size_t(i)] < e, "non-finite MoE top-k id out of bounds");
                require(std::isfinite(gw[size_t(i)]) && gw[size_t(i)] >= 0.f, "non-finite MoE top-k weight invalid");
                if (gsl) require((*gsl)[size_t(i)] == slot_of[size_t(gi[size_t(i)])], "non-finite MoE top-k slot mismatch");
            }
        };
        for (bool warp : {true, false}) {
            tqllm_cuda::moe_topk_variant(d_bad.p, d_ids.p, d_w.p, d_sw.p, e, k, n, 1.f, warp, nullptr);
            ck(cudaDeviceSynchronize());
            check_safe(warp ? "moe_topk(warp)" : "moe_topk(block)", d_ids.get(unk), d_w.get(unk), nullptr, n * k);
        }
        tqllm_cuda::moe_topk_slots(d_bad.p, d_so.p, d_ids.p, d_sl.p, d_w.p, d_sw.p, e, k, n, 1.f, 0, false, nullptr);
        ck(cudaDeviceSynchronize());
        {
            const auto gi = d_ids.get(unk), gsl = d_sl.get(unk);
            check_safe("moe_topk_slots", gi, d_w.get(unk), &gsl, n * k);
        }
        // moe_route_topk_slots_f32: aligned fast path (e=128 hits warp-0 fast path), unaligned fallback, and NaN safety.
        std::vector<float> w_gate(ue * uh), w_sh(uh), x_pad(uh + 4u, 0.f);
        for (size_t i = 0; i < w_gate.size(); ++i) w_gate[i] = 0.05f * std::sin(float(i) * 0.37f);
        for (int i = 0; i < h; ++i) { w_sh[size_t(i)] = 0.04f * std::cos(float(i)); x_pad[size_t(i + 1)] = 0.3f * std::sin(float(i) * 0.19f); }
        Device<float> dw(w_gate.size()), dws(w_sh.size()), dxp(x_pad.size()), dl1(ue + 1u), dl2(ue + 1u);
        Device<float> dw1(uk), dw2(uk), dsw1(1), dsw2(1);
        Device<int> di1(uk), di2(uk), ds1(uk), ds2(uk);
        dw.put(w_gate); dws.put(w_sh); dxp.put(x_pad);
        // Unaligned x = dxp.p + 1 forces the router + topk_slots fallback; must match split router+topk_slots.
        tqllm_cuda::moe_router_f32(dw.p, dws.p, dxp.p + 1, dl1.p, h, e, 1, nullptr);
        tqllm_cuda::moe_topk_slots(dl1.p, d_so.p, di1.p, ds1.p, dw1.p, dsw1.p, e, k, 1, 1.f, 0, false, nullptr);
        tqllm_cuda::moe_route_topk_slots_f32(dw.p, dws.p, dxp.p + 1, dl2.p, d_so.p, di2.p, ds2.p, dw2.p, dsw2.p,
                                             e, h, k, 1.f, 0, false, nullptr);
        ck(cudaDeviceSynchronize());
        require(di1.get(uk) == di2.get(uk) && ds1.get(uk) == ds2.get(uk),
                "moe_route_topk_slots_f32 unaligned fallback ids/slots mismatch");
        // Aligned NaN input hits route_topk_slots_256_f32_k directly (including e=128 warp-0 fast path).
        std::vector<float> nan_x(uh, qnan);
        Device<float> dnx(uh);
        dnx.put(nan_x);
        tqllm_cuda::moe_route_topk_slots_f32(dw.p, dws.p, dnx.p, dl2.p, d_so.p, di2.p, ds2.p, dw2.p, dsw2.p,
                                             e, h, k, 1.f, 0, false, nullptr);
        ck(cudaDeviceSynchronize());
        {
            const auto gi = di2.get(uk), gsl = ds2.get(uk);
            check_safe("moe_route_topk_slots_f32(nan)", gi, dw2.get(uk), &gsl, k);
        }
    }
    std::puts("MoE non-finite logits + unaligned route_topk_slots_f32 fallback (E=64,128): PASS");
}

int main() {
    try {
        fused_shared_test();
        skip_weights_test();
        nonfinite_and_route_fallback_test();
        route_test();
        // Decode (grouped matvec) and prefill (grouped GEMM) for every format with grouped-expert
        // support -- not just the three that were wired first.
        for (const auto & sp : kSpecs) {
            // Volta: the loaders whose runtime formats have a volta_expert.cu kernel (not Q2_K, IQ2_XXS, IQ2_XS, IQ1_S)
            if (!tqllm::has_mma_m16n8() && (sp.type == 10 || sp.type == 16 || sp.type == 17 || sp.type == 19 || sp.type == 29)) {
                std::printf("GGUF %2u (%s): skipped below sm_80 (no Volta expert kernel for this format)\n", sp.type, sp.name);
                continue;
            }
            for (int n : {1, 5, 17}) for (bool per : {false, true}) grouped_test(sp.type, n, per);
            for (int n : {1, 5, 65, 129}) for (bool per : {false, true}) grouped_test(sp.type, n, per, true);
            for (int n : {1, 5, 17}) for (bool per : {false, true}) split_test(sp.type, n, per, false);
            for (int n : {5, 65, 129}) for (bool per : {false, true}) split_test(sp.type, n, per, true);
            for (bool gemm : {false, true}) split_test(sp.type, 5, false, gemm, {4});  // cold set smaller than k
            for (int n : {1, 5}) overlap_test(sp.type, n);
            for (int n : {1, 2, 5}) stage_test(sp.type, n);
            cache_test(sp.type);
            for (int n : {1, 5}) pair_test(sp.type, n);
        }
        attention_group_test();
        combine_test();
        ck(cudaDeviceSynchronize());
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
