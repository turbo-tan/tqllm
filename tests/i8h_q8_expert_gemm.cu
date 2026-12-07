// INT8-activation grouped and dense GEMMs for I8H (fmt 15, scale per 16) and Q8E (fmt 18, compact Q8_0 expert,
// scale per 32), plus fused gate+up+SwiGLU and TQFN_TILED bit-identicality.
#include "device_caps.hpp"
#include "packed_experts.hpp"
#include "quant_kernels.cuh"
#include "weight_format.hpp"
#include "gguf.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <vector>

static int failures = 0;
static void check(bool ok, const char * what, double v = 0) {
    if (!ok) ++failures;
    std::printf("%s %s (%.3g)\n", ok ? "ok  " : "FAIL", what, v);
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

struct Dev {
    void * p = nullptr;
    Dev() = default;
    Dev(const Dev &) = delete;
    Dev & operator=(const Dev &) = delete;
    Dev(Dev && o) noexcept : p(o.p) { o.p = nullptr; }
    Dev & operator=(Dev && o) noexcept {
        if (this != &o) { if (p) cudaFree(p); p = o.p; o.p = nullptr; }
        return *this;
    }
    template <class T> T * as() { return static_cast<T *>(p); }
    ~Dev() { if (p) cudaFree(p); }
};
static Dev up(const void * h, size_t bytes) {
    Dev d; CK(cudaMalloc(&d.p, bytes)); CK(cudaMemcpy(d.p, h, bytes, cudaMemcpyHostToDevice)); return d;
}
static Dev zero(size_t bytes) {
    Dev d; CK(cudaMalloc(&d.p, bytes)); CK(cudaMemset(d.p, 0, bytes)); return d;
}

struct Routing { int E, topk, cap, tokens; std::vector<int> counts, groups, slots; };
static Routing route(int tokens, int E, int topk, std::mt19937 & rng) {
    Routing r{E, topk, 0, tokens, std::vector<int>(E, 0), {}, std::vector<int>(size_t(tokens) * topk, 0)};
    std::vector<std::vector<int>> per(E);
    for (int tok = 0; tok < tokens; ++tok) {
        std::vector<int> ch;
        while (int(ch.size()) < topk) {
            int e = int(rng() % E);
            if (std::find(ch.begin(), ch.end(), e) == ch.end()) ch.push_back(e);
        }
        for (int j = 0; j < topk; ++j) {
            r.slots[size_t(tok) * topk + j] = ch[j];
            per[ch[j]].push_back(tok * topk + j);
        }
    }
    for (auto & v : per) r.cap = std::max(r.cap, int(v.size()));
    r.groups.assign(size_t(E) * r.cap, 0);
    for (int e = 0; e < E; ++e) {
        r.counts[e] = int(per[e].size());
        std::copy(per[e].begin(), per[e].end(), r.groups.begin() + size_t(e) * r.cap);
    }
    return r;
}

struct I8Bank {
    int E, rows, k, spb;
    std::vector<int8_t> w;
    std::vector<__half> s;
};
static I8Bank make_i8_bank(int E, int rows, int k, int spb, std::mt19937 & rng, bool exact_p2) {
    I8Bank b{E, rows, k, spb, std::vector<int8_t>(size_t(E) * rows * k),
             std::vector<__half>(size_t(E) * rows * (k / 32) * spb)};
    for (auto & v : b.w) {
        int q = int(rng() % 255) - 127;
        v = int8_t(q);
    }
    std::uniform_real_distribution<float> us(1e-3f, 0.25f);
    for (size_t i = 0; i < b.s.size(); ++i) {
        // Make even vs odd 16-group scales starkly different for spb == 2 so a per-32 bug fails loudly.
        float sc = exact_p2 ? std::ldexp(1.f, -int(rng() % 8)) : us(rng);
        if (spb == 2 && (i & 1)) sc *= 0.03125f;
        b.s[i] = __float2half(sc);
    }
    return b;
}
static double i8_weight(const I8Bank & b, int e, int r, int kk) {
    const size_t idx = (size_t(e) * b.rows + r) * b.k + kk;
    const size_t sidx = ((size_t(e) * b.rows + r) * (b.k / 32) + kk / 32) * b.spb + (b.spb == 2 ? ((kk / 16) & 1) : 0);
    return double(b.w[idx]) * double(__half2float(b.s[sidx]));
}

static std::vector<__half> make_act(int rows, int k, std::mt19937 & rng, bool exact, const std::vector<int> & zero_rows) {
    std::vector<__half> x(size_t(rows) * k);
    std::normal_distribution<float> nx(0.f, 0.4f);
    for (int r = 0; r < rows; ++r) {
        const bool is_zero = std::find(zero_rows.begin(), zero_rows.end(), r) != zero_rows.end();
        for (int blk = 0; blk < k / 32; ++blk) {
            const float sc = exact ? std::ldexp(1.f, -int(rng() % 10)) : 1.f;
            const int big = int(rng() % 32);
            for (int j = 0; j < 32; ++j) {
                float v = 0.f;
                if (!is_zero) {
                    v = exact ? sc * float(j == big ? (rng() % 2 ? 127 : -127) : int(rng() % 255) - 127) : nx(rng);
                }
                x[size_t(r) * k + blk * 32 + j] = __float2half(v);
            }
        }
    }
    return x;
}

static void test_grouped_i8(int fmt, int spb, int rows, int k, bool per_expert, int mode, bool exact, bool tiled) {
    std::mt19937 rng(uint32_t(fmt * 101 + mode * 17 + k + (per_expert ? 3 : 0) + (tiled ? 7 : 0)));
    const int E = 6, topk = 2, tokens = 140, A = tokens * topk;
    const Routing r = route(tokens, E, topk, rng);
    const I8Bank b = make_i8_bank(E, rows, k, spb, rng, exact);
    const int act_rows = per_expert ? A : tokens;
    const auto x = make_act(act_rows, k, rng, exact, {0, 7});
    const int nb = k / 32;

    std::vector<int8_t> w_host = b.w;
    if (tiled) {
        const int bpb = tqllm_cuda::tiled_block_bytes(fmt);
        check(bpb == 32, "tiled_block_bytes == 32 for I8H/Q8E", bpb);
        for (int e = 0; e < E; ++e) {
            const size_t stride = size_t(rows) * k;
            tqllm_cuda::tile_expert_rows(reinterpret_cast<const char *>(b.w.data()) + e * stride,
                                         reinterpret_cast<char *>(w_host.data()) + e * stride, rows, k, 32);
        }
    }
    Dev dw = up(w_host.data(), w_host.size()), ds = up(b.s.data(), b.s.size() * 2), dx = up(x.data(), x.size() * 2);
    Dev dcnt = up(r.counts.data(), r.counts.size() * 4), dgrp = up(r.groups.data(), r.groups.size() * 4);
    Dev dy16 = zero(size_t(A) * rows * 2), dy8 = zero(size_t(A) * rows * 2);
    Dev dxq = zero(size_t(act_rows) * k), dxs = zero(size_t(act_rows) * nb * 4), dxsum = zero(size_t(act_rows) * nb * 4);

    tqllm_cuda::set_tiled_experts(tiled);
    tqllm_cuda::k_quant_act_rows(dx.as<__half>(), nullptr, nullptr, 0, 0, act_rows, k,
                                 dxq.as<int8_t>(), dxs.as<float>(), dxsum.as<int16_t>(), nullptr, mode);
    tqllm_cuda::k_expert_gemm(fmt, dw.as<uint8_t>(), ds.p, dx.as<__half>(), dy16.as<__nv_bfloat16>(),
                              rows, k, dcnt.as<int>(), dgrp.as<int>(), r.cap, E, topk, per_expert, nullptr);
    tqllm_cuda::k_expert_gemm_i8(fmt, dw.as<uint8_t>(), ds.p, dxq.as<int8_t>(), dxs.as<float>(), dxsum.as<int16_t>(),
                                 dy8.as<__nv_bfloat16>(), rows, k, dcnt.as<int>(), dgrp.as<int>(), r.cap, E, topk, per_expert, nullptr, mode);
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    tqllm_cuda::set_tiled_experts(false);

    std::vector<__nv_bfloat16> o16(size_t(A) * rows), o8(o16.size());
    CK(cudaMemcpy(o16.data(), dy16.p, o16.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o8.data(), dy8.p, o8.size() * 2, cudaMemcpyDeviceToHost));

    double max_err = 0.0, se = 0.0, sy = 0.0, typ = 0.0;
    std::mt19937 pick(11);
    struct Sample { double acc, v8, v16; };
    std::vector<Sample> samples;
    for (int e = 0; e < E; ++e) {
        for (int i = 0; i < r.counts[e]; ++i) {
            const int asg = r.groups[size_t(e) * r.cap + i], in = per_expert ? asg : asg / topk;
            for (int rr = 0; rr < 6; ++rr) {
                const int row = int(pick() % rows);
                double acc = 0.0;
                for (int kk = 0; kk < k; ++kk) acc += i8_weight(b, e, row, kk) * double(__half2float(x[size_t(in) * k + kk]));
                samples.push_back({acc, double(__bfloat162float(o8[size_t(asg) * rows + row])),
                                   double(__bfloat162float(o16[size_t(asg) * rows + row]))});
                typ += acc * acc;
            }
        }
    }
    typ = std::sqrt(typ / std::max<size_t>(1, samples.size()));
    double max_err16 = 0.0;  // the fp16 GEMM against the plain host reference (a tiled bank read as plain rows fails here)
    for (const auto & sm : samples) {
        const double sc = std::fabs(sm.acc) + 0.05 * typ;
        max_err = std::max(max_err, std::fabs(sm.v8 - sm.acc) / sc);
        max_err16 = std::max(max_err16, std::fabs(sm.v16 - sm.acc) / sc);
        se += (sm.v8 - sm.v16) * (sm.v8 - sm.v16);
        sy += sm.v16 * sm.v16;
    }
    const double rms = std::sqrt(se / std::max(1e-30, sy));
    char msg[160];
    std::snprintf(msg, sizeof(msg), "grouped i8 fmt=%d k=%d pe=%d mode=%d exact=%d tiled=%d", fmt, k, per_expert, mode, exact, tiled);
    const double lim = (mode == 2 || mode == 4) ? 0.08 : (exact ? 1e-2 : 0.02);
    check((exact && mode != 2 && mode != 4 ? max_err < 1e-2 : rms < lim) && std::isfinite(max_err), msg, exact ? max_err : rms);
    std::snprintf(msg, sizeof(msg), "grouped fp16 fmt=%d k=%d pe=%d tiled=%d vs host reference", fmt, k, per_expert, tiled);
    check(max_err16 < 0.03 && std::isfinite(max_err16), msg, max_err16);
}

static void test_dense_i8(int fmt, int spb, int rows, int k, int ncols, int mode) {
    std::mt19937 rng(uint32_t(fmt * 37 + mode * 13 + ncols));
    const I8Bank b = make_i8_bank(1, rows, k, spb, rng, true);
    const auto x = make_act(ncols, k, rng, true, {2});
    const int nb = k / 32;
    Dev dw = up(b.w.data(), b.w.size()), ds = up(b.s.data(), b.s.size() * 2), dx = up(x.data(), x.size() * 2);
    Dev dxq = zero(size_t(ncols) * k), dxs = zero(size_t(ncols) * nb * 4), dxsum = zero(size_t(ncols) * nb * 4);
    Dev dy = zero(size_t(ncols) * rows * 4);
    tqllm_cuda::k_quant_act_rows(dx.as<__half>(), nullptr, nullptr, 0, 0, ncols, k,
                                 dxq.as<int8_t>(), dxs.as<float>(), dxsum.as<int16_t>(), nullptr, mode);
    const bool ok = tqllm_cuda::u4h_family_gemm_i8_f32(fmt, dw.as<uint8_t>(), ds.p,
                                                       dxq.as<int8_t>(), dxs.as<float>(), dxsum.as<int16_t>(),
                                                       dy.as<float>(), rows, k, ncols, nullptr, rows, mode);
    check(ok, "u4h_family_gemm_i8_f32 supported", double(fmt));
    if (!ok) return;
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    std::vector<float> out(size_t(ncols) * rows);
    CK(cudaMemcpy(out.data(), dy.p, out.size() * 4, cudaMemcpyDeviceToHost));
    double max_err = 0.0, typ = 0.0;
    for (int c = 0; c < ncols; c += 5) {
        for (int r = 0; r < rows; r += 7) {
            double acc = 0.0;
            for (int kk = 0; kk < k; ++kk) acc += i8_weight(b, 0, r, kk) * double(__half2float(x[size_t(c) * k + kk]));
            max_err = std::max(max_err, std::fabs(double(out[size_t(c) * rows + r]) - acc));
            typ += acc * acc;
        }
    }
    const double rel = max_err / std::max(1e-12, std::sqrt(typ / std::max(1, (ncols / 5) * (rows / 7))));
    char msg[128];
    std::snprintf(msg, sizeof(msg), "dense i8 fmt=%d rows=%d k=%d ncols=%d mode=%d", fmt, rows, k, ncols, mode);
    check(rel < 1e-4 && std::isfinite(rel), msg, rel);
}

// Decode kernels (k_expert_matvec, _dedup, matvec2, dedup2) on a bank stored plain or TQFN_TILED, against the plain
// host reference: a tiled bank read as plain rows gives garbage (UD-Q8_K_XL decode on sm_80+, 12-07).
static void test_decode_i8(int fmt, int spb, int rows, int k, bool tiled) {
    std::mt19937 rng(uint32_t(fmt * 7 + k + (tiled ? 1 : 0)));
    const int E = 5, n = 3, topk = 2, A = n * topk;
    const I8Bank b = make_i8_bank(E, rows, k, spb, rng, false), b2 = make_i8_bank(E, rows, k, spb, rng, false);
    const auto x = make_act(A, k, rng, false, {});
    std::vector<int8_t> w1 = b.w, w2 = b2.w;
    if (tiled) {
        const size_t stride = size_t(rows) * k;
        for (int e = 0; e < E; ++e) {
            tqllm_cuda::tile_expert_rows(reinterpret_cast<const char *>(b.w.data()) + e * stride, reinterpret_cast<char *>(w1.data()) + e * stride, rows, k, 32);
            tqllm_cuda::tile_expert_rows(reinterpret_cast<const char *>(b2.w.data()) + e * stride, reinterpret_cast<char *>(w2.data()) + e * stride, rows, k, 32);
        }
    }
    std::vector<int> ids(A);
    for (int a = 0; a < A; ++a) ids[size_t(a)] = int(rng() % E);
    // dedup groups: one per assignment, input row = token (gate / up) or assignment (down), output row = assignment
    std::vector<int> dmap_tok(size_t(A) * tqllm_cuda::kDedupStride, -1), dmap_asg(dmap_tok.size(), -1);
    for (int a = 0; a < A; ++a) {
        int * d = dmap_tok.data() + size_t(a) * tqllm_cuda::kDedupStride, * e = dmap_asg.data() + size_t(a) * tqllm_cuda::kDedupStride;
        d[0] = e[0] = ids[size_t(a)]; d[1] = e[1] = 1;
        d[2] = a / topk; e[2] = a;
        d[2 + tqllm_cuda::kDedupCols] = e[2 + tqllm_cuda::kDedupCols] = a;
    }
    Dev dw = up(w1.data(), w1.size()), ds = up(b.s.data(), b.s.size() * 2), dw2 = up(w2.data(), w2.size()), ds2 = up(b2.s.data(), b2.s.size() * 2);
    Dev dx = up(x.data(), x.size() * 2), dids = up(ids.data(), ids.size() * 4);
    Dev dtok = up(dmap_tok.data(), dmap_tok.size() * 4), dasg = up(dmap_asg.data(), dmap_asg.size() * 4);
    const size_t ob = size_t(A) * rows * 2;
    Dev y_mv = zero(ob), y_pe = zero(ob), y_dd = zero(ob), y_ddpe = zero(ob), y_pa = zero(ob), y_pb = zero(ob), y_da = zero(ob), y_db = zero(ob);
    const auto * w = dw.as<uint8_t>(), * wb = dw2.as<uint8_t>();
    tqllm_cuda::set_tiled_experts(tiled);
    tqllm_cuda::k_expert_matvec(fmt, w, ds.p, dx.as<__half>(), y_mv.as<__nv_bfloat16>(), rows, k, dids.as<int>(), n, topk, false, nullptr);
    tqllm_cuda::k_expert_matvec(fmt, w, ds.p, dx.as<__half>(), y_pe.as<__nv_bfloat16>(), rows, k, dids.as<int>(), n, topk, true, nullptr);
    tqllm_cuda::k_expert_matvec_dedup(fmt, w, ds.p, dx.as<__half>(), y_dd.as<__nv_bfloat16>(), rows, k, dtok.as<int>(), A, nullptr);
    tqllm_cuda::k_expert_matvec_dedup(fmt, w, ds.p, dx.as<__half>(), y_ddpe.as<__nv_bfloat16>(), rows, k, dasg.as<int>(), A, nullptr);
    tqllm_cuda::k_expert_matvec2(fmt, w, ds.p, wb, ds2.p, dx.as<__half>(), y_pa.as<__nv_bfloat16>(), y_pb.as<__nv_bfloat16>(), rows, k,
                                 dids.as<int>(), n, topk, nullptr);
    tqllm_cuda::k_expert_matvec_dedup2(fmt, w, ds.p, wb, ds2.p, dx.as<__half>(), y_da.as<__nv_bfloat16>(), y_db.as<__nv_bfloat16>(), rows, k,
                                       dtok.as<int>(), A, nullptr);
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    tqllm_cuda::set_tiled_experts(false);
    auto get = [&](Dev & d) { std::vector<__nv_bfloat16> h(size_t(A) * rows); CK(cudaMemcpy(h.data(), d.p, ob, cudaMemcpyDeviceToHost)); return h; };
    struct Out { const char * name; std::vector<__nv_bfloat16> y; const I8Bank * bank; bool per_asg; };
    const Out outs[] = {{"matvec", get(y_mv), &b, false}, {"matvec per-expert input", get(y_pe), &b, true},
                        {"dedup", get(y_dd), &b, false}, {"dedup per-assignment input", get(y_ddpe), &b, true},
                        {"matvec2 a", get(y_pa), &b, false}, {"matvec2 b", get(y_pb), &b2, false},
                        {"dedup2 a", get(y_da), &b, false}, {"dedup2 b", get(y_db), &b2, false}};
    for (const auto & o : outs) {
        double max_err = 0.0, typ = 0.0;
        std::vector<double> ref(size_t(A) * rows);
        for (int a = 0; a < A; ++a) {
            const int in = o.per_asg ? a : a / topk;
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int kk = 0; kk < k; ++kk) acc += i8_weight(*o.bank, ids[size_t(a)], r, kk) * double(__half2float(x[size_t(in) * k + kk]));
                ref[size_t(a) * rows + r] = acc; typ += acc * acc;
            }
        }
        typ = std::sqrt(typ / double(ref.size()));
        for (size_t i = 0; i < ref.size(); ++i)
            max_err = std::max(max_err, std::fabs(double(__bfloat162float(o.y[i])) - ref[i]) / (std::fabs(ref[i]) + 0.05 * typ));
        char msg[160];
        std::snprintf(msg, sizeof(msg), "decode %s fmt=%d k=%d tiled=%d vs host reference", o.name, fmt, k, tiled);
        check(max_err < 0.03 && std::isfinite(max_err), msg, max_err);
    }
}

static __global__ void swiglu_bf16_h_ref_k(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = __bfloat162float(g[i]);
        o[i] = __float2half_rn(a / (1.f + expf(-a)) * __bfloat162float(u[i]));
    }
}

static void test_gateup_and_q8e() {
    std::mt19937 rng(42);
    const int E = 4, rows = 64, k = 256, tokens = 70, topk = 2, A = tokens * topk;
    const Routing r = route(tokens, E, topk, rng);
    const auto * q8_dense = tqllm::weight_format(tqllm::GGML_Q8_0);
    const auto * q8_exp = tqllm::expert_weight_format(tqllm::GGML_Q8_0);
    std::vector<char> tiny_q8(64 / 32 * 34, 0);
    std::vector<std::unique_ptr<Dev>> tiny_owned;
    const tqllm::Mat md = q8_dense->load(tiny_q8, 1, 64, [&](const void * h, size_t nb) {
        tiny_owned.push_back(std::make_unique<Dev>(up(h, nb)));
        return (const void *)tiny_owned.back()->p;
    }, nullptr);
    check(md.fmt && md.fmt->u4h_id() == 15, "dense Q8_0 -> I8H (15)", md.fmt ? md.fmt->u4h_id() : -1);
    check(q8_exp && q8_exp->u4h_id() == 18, "expert Q8_0 -> Q8E (18)", q8_exp ? q8_exp->u4h_id() : -1);
    check(q8_exp && q8_exp->aux_row_bytes(k) == size_t(k / 32) * 2, "Q8E aux_row_bytes is 1 FP16 per 32",
          q8_exp ? double(q8_exp->aux_row_bytes(k)) : -1);

    std::vector<char> raw_g(size_t(E) * rows * (k / 32) * 34), raw_u(raw_g.size());
    for (auto & v : raw_g) v = char(rng());
    for (auto & v : raw_u) v = char(rng());
    const __half sc = __float2half_rn(0.02f);
    for (size_t b = 0; b < raw_g.size(); b += 34) {
        std::memcpy(raw_g.data() + b, &sc, 2);
        std::memcpy(raw_u.data() + b, &sc, 2);
    }
    std::vector<std::unique_ptr<Dev>> owned;
    tqllm::Upload upload = [&](const void * h, size_t nb) {
        owned.push_back(std::make_unique<Dev>(up(h, nb)));
        return (const void *)owned.back()->p;
    };
    const tqllm::Mat mg = q8_exp->load(raw_g, E * rows, k, upload, nullptr);
    const tqllm::Mat mu = q8_exp->load(raw_u, E * rows, k, upload, nullptr);
    const auto x = make_act(tokens, k, rng, false, {});
    Dev dx = up(x.data(), x.size() * 2), dcnt = up(r.counts.data(), r.counts.size() * 4), dgrp = up(r.groups.data(), r.groups.size() * 4);
    Dev dg_out = zero(size_t(A) * rows * 2), du_out = zero(size_t(A) * rows * 2), dax_ref = zero(size_t(A) * rows * 2), dax_fus = zero(size_t(A) * rows * 2);

    check(mg.fmt->expert_gemm(mg, dx.as<__half>(), dg_out.as<__nv_bfloat16>(), rows, dcnt.as<int>(), dgrp.as<int>(), r.cap, E, topk, false, nullptr),
          "Q8E expert_gemm gate");
    check(mu.fmt->expert_gemm(mu, dx.as<__half>(), du_out.as<__nv_bfloat16>(), rows, dcnt.as<int>(), dgrp.as<int>(), r.cap, E, topk, false, nullptr),
          "Q8E expert_gemm up");
    swiglu_bf16_h_ref_k<<<unsigned((size_t(A) * rows + 255) / 256), 256>>>(dg_out.as<__nv_bfloat16>(), du_out.as<__nv_bfloat16>(), dax_ref.as<__half>(), size_t(A) * rows);
    check(mg.fmt->expert_gemm_gateup(mg, mu, dx.as<__half>(), dax_fus.as<__half>(), rows, dcnt.as<int>(), dgrp.as<int>(), r.cap, E, topk, nullptr),
          "Q8E expert_gemm_gateup");
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());

    std::vector<__nv_bfloat16> hg(size_t(A) * rows), hu(size_t(A) * rows);
    std::vector<__half> href(size_t(A) * rows), hfus(size_t(A) * rows);
    CK(cudaMemcpy(hg.data(), dg_out.p, hg.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hu.data(), du_out.p, hu.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(href.data(), dax_ref.p, href.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hfus.data(), dax_fus.p, hfus.size() * 2, cudaMemcpyDeviceToHost));
    size_t n_diff = 0;
    for (size_t i = 0; i < href.size(); ++i) {
        if (std::memcmp(&href[i], &hfus[i], 2) != 0) {
            if (n_diff < 12) {
                std::printf("  diff[%zu] (asg=%zu row=%zu): g=%g u=%g ref=%g (0x%04x) fus=%g (0x%04x)\n",
                            i, i / rows, i % rows, __bfloat162float(hg[i]), __bfloat162float(hu[i]),
                            __half2float(href[i]), uint16_t(reinterpret_cast<uint16_t &>(href[i])),
                            __half2float(hfus[i]), uint16_t(reinterpret_cast<uint16_t &>(hfus[i])));
            }
            ++n_diff;
        }
    }
    check(n_diff == 0, "Q8E gateup bit-identical to 2x expert_gemm + SwiGLU", double(n_diff));
}

int main() {
    tqllm::skip_test_without_mma("i8h_q8_expert_gemm");
    for (int mode : {1, 2, 3, 4}) {
        test_grouped_i8(15, 2, 64, 128, false, mode, true, false);
        test_grouped_i8(15, 2, 64, 256, true, mode, false, true);
        test_grouped_i8(18, 1, 64, 128, false, mode, true, false);
        test_grouped_i8(18, 1, 64, 256, true, mode, false, true);
    }
    for (bool tiled : {false, true}) {  // Qwen4-35B-A3B expert shapes: gate / up 512 x 2048, down 2048 x 512
        test_grouped_i8(18, 1, 512, 2048, false, 1, false, tiled);
        test_grouped_i8(18, 1, 2048, 512, true, 1, false, tiled);
        test_decode_i8(18, 1, 512, 2048, tiled);
        test_decode_i8(15, 2, 64, 256, tiled);
        test_decode_i8(18, 1, 64, 256, tiled);
        test_decode_i8(18, 1, 48, 512, tiled);
    }
    test_dense_i8(15, 2, 96, 128, 72, 1);
    test_dense_i8(18, 1, 96, 128, 72, 1);
    test_gateup_and_q8e();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::puts("all i8h/q8 expert GEMM checks passed");
    return 0;
}
