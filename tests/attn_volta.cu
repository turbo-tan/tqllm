// Volta attention kernels (attn_volta.cu) through the routed launchers: multi-query verify (chain, width independence,
// int8 Q8 cache), two-part tree verify, QSA rows and prefill (causal, bidirectional) against an FP64 CPU reference over
// the same BF16 inputs. On sm_80 or newer GPUs the same launches also run on the sm_80 kernels and the two are compared.
// On a GPU below sm_80 only the Volta kernels run (the sm_80 ones trap there).
#include "attn_route.hpp"
#include "common.cuh"
#include "kv_dense.cuh"
#include "kv_tq3.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
using bf16 = __nv_bfloat16;
constexpr int D = 256;
int failures = 0;
bool sm80 = false;

void check(bool ok, const char * what, double err) {
    std::printf("%-58s max |err| %.5f  %s\n", what, err, ok ? "OK" : "FAIL");
    if (!ok) ++failures;
}
template <class T> T * upload(const std::vector<T> & h) {
    T * d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
std::vector<float> down(const bf16 * d, size_t n) {
    std::vector<bf16> h(n);
    cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost);
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = __bfloat162float(h[i]);
    return f;
}
std::vector<float> rnd_bf(size_t n, std::mt19937 & rng, float s = 1.f) {
    std::uniform_real_distribution<float> u(-2.5f, 2.5f);
    std::vector<float> v(n);
    for (auto & x : v) x = __bfloat162float(__float2bfloat16_rn(u(rng) * s));
    return v;
}
std::vector<bf16> to_bf(const std::vector<float> & f) {
    std::vector<bf16> b(f.size());
    for (size_t i = 0; i < f.size(); ++i) b[i] = __float2bfloat16_rn(f[i]);
    return b;
}
// one (query row, head): softmax over the given key slots
void ref_row(const float * q, const std::vector<float> & k, const std::vector<float> & v, const std::vector<int> & keys,
             int kvh, int c, float scale, float * out) {
    std::vector<double> s(keys.size());
    double m = -1e300;
    for (size_t j = 0; j < keys.size(); ++j) {
        double d = 0;
        for (int e = 0; e < D; ++e) d += double(q[e]) * k[(size_t(keys[j]) * kvh + c) * D + e];
        s[j] = d * scale;
        m = std::max(m, s[j]);
    }
    double z = 0;
    for (auto & x : s) z += (x = std::exp(x - m));
    for (int e = 0; e < D; ++e) {
        double o = 0;
        for (size_t j = 0; j < keys.size(); ++j) o += s[j] * v[(size_t(keys[j]) * kvh + c) * D + e];
        out[e] = float(o / z);
    }
}
double maxdiff(const std::vector<float> & a, const std::vector<float> & b) {
    double e = 0;
    for (size_t i = 0; i < a.size(); ++i) e = std::max(e, double(std::fabs(a[i] - b[i])));
    return e;
}
// run fn on the Volta kernels (and on the sm_80 ones when this GPU has them); returns {volta, sm80 or empty}
template <class F> std::pair<std::vector<float>, std::vector<float>> both(F fn) {
    std::pair<std::vector<float>, std::vector<float>> r;
    tqllm_dev::attn_volta_override() = 1;
    r.first = fn();
    if (sm80) {
        tqllm_dev::attn_volta_override() = 0;
        r.second = fn();
    }
    tqllm_dev::attn_volta_override() = -1;
    return r;
}
// sm80_lossy: the sm_80 kernel rounds more than the Volta one (TQ3: int8 Q); the two may differ by tol plus its own error
void report(const char * what, const std::pair<std::vector<float>, std::vector<float>> & got, const std::vector<float> & want,
            double tol = 0.03, bool sm80_lossy = false) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "%s: Volta vs CPU", what);
    check(cudaGetLastError() == cudaSuccess && maxdiff(got.first, want) < tol, buf, maxdiff(got.first, want));
    if (!got.second.empty()) {
        const double own = maxdiff(got.second, want);
        if (sm80_lossy) {
            std::snprintf(buf, sizeof buf, "%s: (sm_80 kernel vs CPU)", what);
            std::printf("%-58s max |err| %.5f\n", buf, own);
        }
        std::snprintf(buf, sizeof buf, "%s: Volta vs sm_80 kernel", what);
        check(maxdiff(got.first, got.second) < tol + (sm80_lossy ? own : 0.0), buf, maxdiff(got.first, got.second));
    }
}

// chain verify: query z sees keys [0, seq0 + z)
void test_chain(int heads, int kvh, int nq, int seq0, int nsplit, std::mt19937 & rng) {
    const int ctx = seq0 + nq;
    const auto q = rnd_bf(size_t(nq) * heads * D, rng), k = rnd_bf(size_t(ctx) * kvh * D, rng), v = rnd_bf(size_t(ctx) * kvh * D, rng);
    bf16 *dq = upload(to_bf(q)), *dk = upload(to_bf(k)), *dv = upload(to_bf(v)), *dy = nullptr;
    cudaMalloc(&dy, q.size() * 2);
    float * part = nullptr;
    cudaMalloc(&part, size_t(tqllm_cuda::attention_mq_partial_floats(heads, nq, nsplit)) * 4);
    int * ds = upload(std::vector<int>{seq0});
    const float scale = 1.f / 16.f;
    auto got = both([&] {
        cudaMemset(dy, 0, q.size() * 2);
        tqllm_cuda::attention_mq256(dq, dk, dv, dy, part, ds, nq, heads, kvh, scale, nsplit, nullptr);
        cudaDeviceSynchronize();
        return down(dy, q.size());
    });
    std::vector<float> want(q.size());
    for (int z = 0; z < nq; ++z) {
        std::vector<int> keys(static_cast<size_t>(seq0 + z));
        for (int j = 0; j < seq0 + z; ++j) keys[size_t(j)] = j;
        for (int h = 0; h < heads; ++h) ref_row(&q[(size_t(z) * heads + h) * D], k, v, keys, kvh, h / (heads / kvh), scale, &want[(size_t(z) * heads + h) * D]);
    }
    char what[96];
    std::snprintf(what, sizeof what, "verify h%d/%d nq %d seq0 %d nsplit %d", heads, kvh, nq, seq0, nsplit);
    report(what, got, want);
    // a query's result does not depend on the verify width: query z alone (query_offset z) == row z of the block
    if (nq > 1) {
        tqllm_dev::attn_volta_override() = 1;
        double diff = 0;
        for (int z = 0; z < nq; ++z) {
            tqllm_cuda::attention_mq256(dq + size_t(z) * heads * D, dk, dv, dy, part, ds, 1, heads, kvh, scale, nsplit, nullptr, z);
            cudaDeviceSynchronize();
            const auto one = down(dy, size_t(heads) * D);
            for (size_t i = 0; i < one.size(); ++i) diff = std::max(diff, double(std::fabs(one[i] - got.first[size_t(z) * heads * D + i])));
        }
        tqllm_dev::attn_volta_override() = -1;
        std::snprintf(what, sizeof what, "verify h%d/%d nq %d: width independent (bitwise)", heads, kvh, nq);
        check(diff == 0, what, diff);
    }
    cudaFree(dq), cudaFree(dk), cudaFree(dv), cudaFree(dy), cudaFree(part), cudaFree(ds);
}

// int8 cache, one FP16 scale per 32 values
void test_q8(int heads, int kvh, int nq, int seq0, int nsplit, std::mt19937 & rng) {
    const int ctx = seq0 + nq;
    std::uniform_int_distribution<int> ib(-127, 127);
    std::uniform_real_distribution<float> us(0.005f, 0.03f);
    std::vector<int8_t> k8(size_t(ctx) * kvh * D), v8(k8.size());
    std::vector<__half> ks(size_t(ctx) * kvh * D / 32), vs(ks.size());
    for (auto & x : k8) x = int8_t(ib(rng));
    for (auto & x : v8) x = int8_t(ib(rng));
    for (auto & x : ks) x = __float2half(us(rng));
    for (auto & x : vs) x = __float2half(us(rng));
    std::vector<float> k(k8.size()), v(v8.size());
    for (size_t i = 0; i < k.size(); ++i) k[i] = float(k8[i]) * __half2float(ks[i / 32]), v[i] = float(v8[i]) * __half2float(vs[i / 32]);
    const auto q = rnd_bf(size_t(nq) * heads * D, rng);
    bf16 *dq = upload(to_bf(q)), *dy = nullptr;
    int8_t *dk = upload(k8), *dv = upload(v8);
    __half *dks = upload(ks), *dvs = upload(vs);
    cudaMalloc(&dy, q.size() * 2);
    float * part = nullptr;
    cudaMalloc(&part, size_t(tqllm_cuda::attention_mq_partial_floats(heads, nq, nsplit)) * 4);
    int * ds = upload(std::vector<int>{seq0});
    const float scale = 1.f / 16.f;
    auto got = both([&] {
        tqllm_cuda::attention_mq256_q8(dq, dk, dv, dks, dvs, dy, part, ds, nq, heads, kvh, scale, nsplit, nullptr);
        cudaDeviceSynchronize();
        return down(dy, q.size());
    });
    std::vector<float> want(q.size());
    for (int z = 0; z < nq; ++z) {
        std::vector<int> keys(static_cast<size_t>(seq0 + z));
        for (int j = 0; j < seq0 + z; ++j) keys[size_t(j)] = j;
        for (int h = 0; h < heads; ++h) ref_row(&q[(size_t(z) * heads + h) * D], k, v, keys, kvh, h / (heads / kvh), scale, &want[(size_t(z) * heads + h) * D]);
    }
    char what[96];
    std::snprintf(what, sizeof what, "verify q8 h%d/%d nq %d seq0 %d", heads, kvh, nq, seq0);
    report(what, got, want);  // the sm_80 kernel rounds the int8 values to BF16: about one BF16 step from the CPU
    cudaFree(dq), cudaFree(dk), cudaFree(dv), cudaFree(dks), cudaFree(dvs), cudaFree(dy), cudaFree(part), cudaFree(ds);
}

std::vector<int> random_tree(int n, std::mt19937 & rng) {
    std::vector<int> par(static_cast<size_t>(n), -1);
    for (int i = 1; i < n; ++i) par[size_t(i)] = std::uniform_int_distribution<int>(0, i - 1)(rng);
    return par;
}
std::vector<int> path_of(const std::vector<int> & par, int z) {
    std::vector<int> p;
    for (int a = z; a >= 0; a = par[size_t(a)]) p.push_back(a);
    std::reverse(p.begin(), p.end());
    return p;
}

// tree verify (two-part): node z at pos + depth sees the committed keys [0, pos) and its path's slots pos + column.
// qsa: rows take the 2048 keys of their 512 selected blocks in place of the committed keys below their split point.
// chain: the verify block is a chain given with parents but without depths (par[i] = i - 1, dep[i] = i, no ddep).
void test_tree(int heads, int kvh, int n, int pos, int nsplit, bool qsa, std::mt19937 & rng, bool chain = false) {
    const int ctx = pos + n;
    std::vector<int> par(static_cast<size_t>(n), -1), dep(static_cast<size_t>(n), 0);
    if (chain) {
        for (int i = 1; i < n; ++i) par[size_t(i)] = i - 1;
        for (int i = 0; i < n; ++i) dep[size_t(i)] = i;
    } else {
        par = random_tree(n, rng);
        for (int i = 1; i < n; ++i) dep[size_t(i)] = dep[size_t(par[size_t(i)])] + 1;
    }
    const auto q = rnd_bf(size_t(n) * heads * D, rng), k = rnd_bf(size_t(ctx) * kvh * D, rng), v = rnd_bf(size_t(ctx) * kvh * D, rng);
    std::vector<int32_t> sel;
    if (qsa) {
        const int blocks = tqllm_dev::tq_split_point(pos) / 4;  // below every row's split point
        for (int z = 0; z < n; ++z) {
            std::vector<int32_t> all(static_cast<size_t>(blocks));
            for (int b = 0; b < blocks; ++b) all[size_t(b)] = b;
            std::shuffle(all.begin(), all.end(), rng);
            sel.insert(sel.end(), all.begin(), all.begin() + 512);
        }
    }
    bf16 *dq = upload(to_bf(q)), *dk = upload(to_bf(k)), *dv = upload(to_bf(v)), *dy = nullptr;
    cudaMalloc(&dy, q.size() * 2);
    float * part = nullptr;
    cudaMalloc(&part, size_t(tqllm_cuda::attention_mq_partial_floats(heads, n, nsplit + 1)) * 4);
    int * dp = upload(std::vector<int>{pos, pos + 1});
    int * dpar = upload(par), * ddep = chain ? nullptr : upload(dep);
    int32_t * dsel = qsa ? upload(sel) : nullptr;
    const float scale = 1.f / 16.f;
    auto got = both([&] {
        cudaMemset(dy, 0, q.size() * 2);
        if (qsa) tqllm_cuda::attention_mq256_qsa(dq, dk, dv, dy, part, dp + 1, n, heads, kvh, scale, nsplit, nullptr, dpar, ddep, dsel, 0, false);
        else tqllm_cuda::attention_mq256(dq, dk, dv, dy, part, dp + 1, n, heads, kvh, scale, nsplit, nullptr, 0, dpar, ddep);
        cudaDeviceSynchronize();
        return down(dy, q.size());
    });
    std::vector<float> want(q.size());
    for (int z = 0; z < n; ++z) {
        const auto p = path_of(par, z);
        const int qpos = pos + int(p.size()) - 1, split = tqllm_dev::tq_split_point(qpos);
        std::vector<int> keys;
        if (qsa)
            for (int i = 0; i < 512; ++i)
                for (int j = 0; j < 4; ++j) keys.push_back(sel[size_t(z) * 512 + size_t(i)] * 4 + j);
        for (int j = qsa ? split : 0; j < pos; ++j) keys.push_back(j);
        for (int c : p) keys.push_back(pos + c);
        for (int h = 0; h < heads; ++h) ref_row(&q[(size_t(z) * heads + h) * D], k, v, keys, kvh, h / (heads / kvh), scale, &want[(size_t(z) * heads + h) * D]);
    }
    char what[96];
    std::snprintf(what, sizeof what, "%s%s h%d/%d n %d pos %d", qsa ? "QSA " : "", chain ? "chain" : "tree", heads, kvh, n, pos);
    report(what, got, want);
    cudaFree(dq), cudaFree(dk), cudaFree(dv), cudaFree(dy), cudaFree(part), cudaFree(dp), cudaFree(dpar), cudaFree(ddep);
    if (dsel) cudaFree(dsel);
}

// prefill: query i sees keys [0, seq0 + i) (causal) or [0, seq0 + nq - 1) (bidirectional)
void test_prefill(int heads, int kvh, int nq, int seq0, bool causal, std::mt19937 & rng) {
    const int ctx = seq0 + nq;
    const auto q = rnd_bf(size_t(nq) * heads * D, rng), k = rnd_bf(size_t(ctx) * kvh * D, rng), v = rnd_bf(size_t(ctx) * kvh * D, rng);
    bf16 *dq = upload(to_bf(q)), *dk = upload(to_bf(k)), *dv = upload(to_bf(v)), *dy = nullptr;
    cudaMalloc(&dy, q.size() * 2);
    int * ds = upload(std::vector<int>{seq0});
    const float scale = 1.f / 16.f;
    auto got = both([&] {
        cudaMemset(dy, 0, q.size() * 2);
        if (causal) tqllm_cuda::attention_mq256_prefill(dq, dk, dv, dy, nullptr, 0, ds, nq, heads, kvh, scale, 1, nullptr);
        else tqllm_cuda::attention_mq256_prefill_bidir(dq, dk, dv, dy, ds, nq, heads, kvh, scale, nullptr);
        cudaDeviceSynchronize();
        return down(dy, q.size());
    });
    std::vector<float> want(q.size());
    for (int i = 0; i < nq; ++i) {
        const int lim = causal ? seq0 + i : seq0 + nq - 1;
        std::vector<int> keys(static_cast<size_t>(lim));
        for (int j = 0; j < lim; ++j) keys[size_t(j)] = j;
        for (int h = 0; h < heads; ++h) ref_row(&q[(size_t(i) * heads + h) * D], k, v, keys, kvh, h / (heads / kvh), scale, &want[(size_t(i) * heads + h) * D]);
    }
    char what[96];
    std::snprintf(what, sizeof what, "prefill %s h%d/%d nq %d seq0 %d", causal ? "causal" : "bidir", heads, kvh, nq, seq0);
    report(what, got, want);
    cudaFree(dq), cudaFree(dk), cudaFree(dv), cudaFree(dy), cudaFree(ds);
}

// TQ3_0 K + V (attention_kv_split): records written by the cache writer, the CPU reference over the decoded records.
// mode 0: chain verify (queries z at seq0 - 1 + z); 1: tree; 2: QSA tree; 3: prefill chunk (nq queries); 4: chain verify block
std::vector<float> tq3_decode(const std::vector<uint8_t> & rec, size_t rows) {
    static const int LV[8] = {-127, -82, -47, -16, 15, 46, 81, 127};
    const uint32_t NEG = 0x696B4B4Au;
    std::vector<float> out(rows * D);
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t * p = rec.data() + r * 112;
        for (int b = 0; b < 8; ++b) {
            uint16_t hb;
            std::memcpy(&hb, p + 2 * b, 2);
            __half_raw hr;
            hr.x = hb;
            const float rms = __half2float(__half(hr));
            uint32_t w[3];
            std::memcpy(w, p + 16 + 12 * b, 12);
            float v[32], x[32];
            for (int c = 0; c < 32; ++c) {
                const int bit = 3 * c, k = bit / 32, sh = bit % 32;
                const uint64_t ww = uint64_t(w[k]) | (k < 2 ? uint64_t(w[k + 1]) << 32 : 0);
                v[c] = float(LV[(ww >> sh) & 7u]) * rms * (1.996684f / 127.f);
            }
            for (int i = 0; i < 32; ++i) {
                double a = 0;
                for (int j = 0; j < 32; ++j) a += (__builtin_popcount(unsigned(i & j)) & 1 ? -1.0 : 1.0) * v[j];
                x[i] = float(a * 0.17677669529663687) * ((NEG >> i) & 1u ? -1.f : 1.f);
            }
            for (int i = 0; i < 32; ++i) out[r * D + b * 32 + i] = x[i];
        }
    }
    return out;
}

void test_tq3(int heads, int kvh, int mode, int n, int pos, int nsplit, std::mt19937 & rng) {
    using tqllm_cuda::KvCodec;
    const int ctx = pos + n + 1, ts = 2 * kvh * D;
    const auto raw = rnd_bf(size_t(ctx) * ts, rng), q = rnd_bf(size_t(n) * heads * D, rng);
    bf16 *draw = upload(to_bf(raw)), *dq = upload(to_bf(q)), *dy = nullptr;
    uint8_t *dk = nullptr, *dv = nullptr;
    cudaMalloc(&dk, size_t(ctx) * kvh * 112), cudaMalloc(&dv, size_t(ctx) * kvh * 112);
    int * d0 = upload(std::vector<int>{0, 1});
    tqllm_cuda::cache_write_kv_side(KvCodec::Tq3, draw, ts, ctx, dk, d0, kvh, D, nullptr);
    tqllm_cuda::cache_write_kv_side(KvCodec::Tq3, draw + kvh * D, ts, ctx, dv, d0, kvh, D, nullptr);
    cudaDeviceSynchronize();
    std::vector<uint8_t> kr(size_t(ctx) * kvh * 112), vr(kr.size());
    cudaMemcpy(kr.data(), dk, kr.size(), cudaMemcpyDeviceToHost), cudaMemcpy(vr.data(), dv, vr.size(), cudaMemcpyDeviceToHost);
    const auto k = tq3_decode(kr, size_t(ctx) * kvh), v = tq3_decode(vr, size_t(ctx) * kvh);
    std::vector<int> par(static_cast<size_t>(n), -1), dep(static_cast<size_t>(n), 0);
    if (mode == 1 || mode == 2) {
        par = random_tree(n, rng);
        for (int i = 1; i < n; ++i) dep[size_t(i)] = dep[size_t(par[size_t(i)])] + 1;
    } else if (mode == 4) {
        for (int i = 1; i < n; ++i) par[size_t(i)] = i - 1;
        for (int i = 0; i < n; ++i) dep[size_t(i)] = i;
    }
    std::vector<int32_t> sel;
    if (mode == 2) {
        const int blocks = tqllm_dev::tq_split_point(pos) / 4;
        for (int z = 0; z < n; ++z) {
            std::vector<int32_t> all(static_cast<size_t>(blocks));
            for (int b = 0; b < blocks; ++b) all[size_t(b)] = b;
            std::shuffle(all.begin(), all.end(), rng);
            sel.insert(sel.end(), all.begin(), all.begin() + 512);
        }
    }
    cudaMalloc(&dy, q.size() * 2);
    const size_t pf = std::max(size_t(tqllm_cuda::attention_mq_partial_floats(heads, n, nsplit + 1)),
                               tqllm_cuda::kv_prefill_partial_floats(n, heads, kvh));
    float * part = nullptr;
    cudaMalloc(&part, pf * 4);
    // mode 0 / 3: *dseq0 = pos + 1 (query z sees keys [0, pos + 1 + z)); tree: *dseq0 = pos + 1, block at slots pos ..
    int * dp = upload(std::vector<int>{pos, pos + 1});
    int *dpar = upload(par), *ddep = mode == 4 ? nullptr : upload(dep);
    int32_t * dsel = mode == 2 ? upload(sel) : nullptr;
    const float scale = 1.f / 16.f;
    const bool tree = mode == 1 || mode == 2 || mode == 4;
    auto got = both([&] {
        cudaMemset(dy, 0, q.size() * 2);
        tqllm_cuda::attention_kv_split(KvCodec::Tq3, KvCodec::Tq3, dq, dk, dv, dy, part, dp + 1, n, heads, kvh, scale,
                                       mode == 3 ? 1 : nsplit, nullptr, tree ? dpar : nullptr, tree ? ddep : nullptr, nullptr,
                                       dsel, 0, false, pf);
        cudaDeviceSynchronize();
        return down(dy, q.size());
    });
    std::vector<float> want(q.size());
    for (int z = 0; z < n; ++z) {
        std::vector<int> keys;
        if (!tree) {
            for (int j = 0; j < pos + 1 + z; ++j) keys.push_back(j);
        } else {
            const auto p = path_of(par, z);
            const int qpos = pos + int(p.size()) - 1, split = tqllm_dev::tq_split_point(qpos);
            if (mode == 2)
                for (int i = 0; i < 512; ++i)
                    for (int j = 0; j < 4; ++j) keys.push_back(sel[size_t(z) * 512 + size_t(i)] * 4 + j);
            for (int j = mode == 2 ? split : 0; j < pos; ++j) keys.push_back(j);
            for (int c : p) keys.push_back(pos + c);
        }
        for (int h = 0; h < heads; ++h) ref_row(&q[(size_t(z) * heads + h) * D], k, v, keys, kvh, h / (heads / kvh), scale, &want[(size_t(z) * heads + h) * D]);
    }
    // K / V decoded from the records: Q is rounded to FP16 in the rotated basis, the CPU uses the decoded values exactly
    static const char * names[] = {"tq3 verify", "tq3 tree", "tq3 QSA tree", "tq3 prefill", "tq3 chain"};
    char what[96];
    std::snprintf(what, sizeof what, "%s h%d/%d n %d pos %d", names[mode], heads, kvh, n, pos);
    report(what, got, want, 0.03, true);  // the sm_80 TQ3 kernels quantise Q to int8 per 128 values
    cudaFree(draw), cudaFree(dq), cudaFree(dy), cudaFree(dk), cudaFree(dv), cudaFree(d0), cudaFree(part), cudaFree(dp),
        cudaFree(dpar), cudaFree(ddep);
    if (dsel) cudaFree(dsel);
}

// --bench: kernel times at the Qwen3.8-27B shape (24 heads, 4 KV heads) on the routed path of this GPU
int bench() {
    const int h = 24, kh = 4, ctx = 8192 + 64;
    std::mt19937 rng(1);
    const auto kv = to_bf(rnd_bf(size_t(ctx) * kh * D, rng)), q = to_bf(rnd_bf(size_t(2048) * h * D, rng));
    bf16 *dk = upload(kv), *dv = upload(kv), *dq = upload(q), *dy = nullptr;
    cudaMalloc(&dy, q.size() * 2);
    float * part = nullptr;
    cudaMalloc(&part, size_t(tqllm_cuda::attention_mq_partial_floats(h, 8, 64)) * 4);
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    auto time = [&](auto fn) {
        fn();
        cudaEventRecord(a);
        for (int i = 0; i < 10; ++i) fn();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        return ms / 10;
    };
    for (int s0 : {1, 2049, 6145}) {
        int * ds = upload(std::vector<int>{s0});
        const float ms = time([&] { tqllm_cuda::attention_mq256_prefill(dq, dk, dv, dy, nullptr, 0, ds, 2048, h, kh, 1.f / 16, 1, nullptr); });
        std::printf("prefill chunk 2048 at %5d: %8.3f ms per layer (%.0f tok/s per layer)\n", s0 - 1, ms, 2048 / ms * 1e3);
        cudaFree(ds);
    }
    for (int nq : {1, 2, 4, 8})
        for (int s0 : {2048, 8192}) {
            int * ds = upload(std::vector<int>{s0});
            const int nsplit = 40;
            const float ms = time([&] { tqllm_cuda::attention_mq256(dq, dk, dv, dy, part, ds, nq, h, kh, 1.f / 16, nsplit, nullptr); });
            std::printf("verify nq %d ctx %5d: %8.1f us per layer\n", nq, s0, ms * 1e3);
            cudaFree(ds);
        }
    std::printf("%s\n", cudaGetErrorString(cudaGetLastError()));
    return 0;
}

void run_all(std::mt19937 & rng) {
    for (auto hk : {std::pair<int, int>{24, 4}, std::pair<int, int>{16, 4}}) {
        const int h = hk.first, kh = hk.second;
        test_chain(h, kh, 1, 1, 4, rng);
        test_chain(h, kh, 1, 700, 5, rng);
        test_chain(h, kh, 3, 40, 3, rng);
        test_chain(h, kh, 8, 333, 5, rng);
        test_chain(h, kh, 12, 129, 2, rng);  // > 48 rows: two launches
        test_tree(h, kh, 8, 333, 6, false, rng);
        test_tree(h, kh, 12, 350, 4, false, rng);
        test_tree(h, kh, 8, 347, 6, false, rng, true);  // the split point moves inside the chain
        test_prefill(h, kh, 1, 1, true, rng);
        test_prefill(h, kh, 65, 1, true, rng);
        test_prefill(h, kh, 200, 37, true, rng);
        test_prefill(h, kh, 65, 1, false, rng);
        test_prefill(h, kh, 130, 20, false, rng);
    }
    test_q8(24, 4, 3, 300, 4, rng);
    for (auto hk : {std::pair<int, int>{24, 4}, std::pair<int, int>{16, 4}}) {
        const int h = hk.first, kh = hk.second;
        test_tq3(h, kh, 0, 1, 700, 5, rng);
        test_tq3(h, kh, 0, 4, 333, 6, rng);
        test_tq3(h, kh, 0, 12, 129, 3, rng);
        test_tq3(h, kh, 1, 8, 333, 6, rng);
        test_tq3(h, kh, 4, 8, 347, 6, rng);
        test_tq3(h, kh, 3, 100, 40, 1, rng);
        test_tq3(h, kh, 3, 300, 2000, 1, rng);
    }
    test_tq3(24, 4, 2, 5, 2600, 6, rng);
    test_tree(24, 4, 5, 2600, 6, true, rng);
    test_tree(16, 4, 8, 3000, 6, true, rng);
}
}  // namespace

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") {  // --bench [volta]: force the Volta kernels
        if (argc > 2 && std::string(argv[2]) == "volta") tqllm_dev::attn_volta_override() = 1;
        return bench();
    }
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    sm80 = major >= 8;
    std::printf("sm_%d%d: Volta kernels%s\n", major, minor, sm80 ? " vs the sm_80 kernels and the CPU" : " vs the CPU");
    // the card's own shared-memory limit, then Turing's 64 KB per block (the smaller block shapes), on any card
    for (size_t limit : {size_t(0), size_t(64 * 1024)}) {
        tqllm_dev::smem_optin_override() = limit;
        std::printf("shared memory per block: %zu KB\n", tqllm_dev::smem_optin() / 1024);
        std::mt19937 rng(7);
        run_all(rng);
    }
    tqllm_dev::smem_optin_override() = 0;
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::printf("CUDA error: %s\n", cudaGetErrorString(err));
        ++failures;
    }
    std::printf(failures ? "attn volta: FAILED (%d)\n" : "attn volta: OK\n", failures);
    return failures ? 1 : 0;
}
