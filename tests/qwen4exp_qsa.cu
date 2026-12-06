#include <cstring>
#include "qwen4exp.hpp"
#include "qwen4exp_kernels.cuh"
#include "formats/kv/kv_format.hpp"
#include "formats/kv/kv_qsa.cuh"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static void ck(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template<class T> struct Device {
    T * p = nullptr;
    explicit Device(size_t count) { ck(cudaMalloc(&p, count * sizeof(T))); }
    ~Device() { cudaFree(p); }
    void put(const std::vector<T> & values) {
        ck(cudaMemcpy(p, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get(size_t count) const {
        std::vector<T> values(count);
        ck(cudaMemcpy(values.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return values;
    }
};

static void check_case(tqllm_cuda::QsaSelector & selector, const std::vector<float> & scores,
                       int cells, int position, int ratio, int top_k) {
    Device<float> device_scores(scores.size());
    Device<int32_t> device_positions(cells);
    Device<uint8_t> device_valid(cells);
    device_scores.put(scores);
    const int width = selector.select(device_scores.p, cells, position,
                                      device_positions.p, device_valid.p, nullptr);
    const auto expected = tqllm::qsa_select_visible(scores, cells, position, ratio, top_k);
    if (width != int(expected.positions.size()) || device_positions.get(width) != expected.positions ||
        device_valid.get(width) != expected.valid)
        throw std::runtime_error("QSA device selection differs from CPU oracle");
}

static void check_scores(int blocks, int heads, int dim) {
    std::vector<float> keys(size_t(blocks) * dim), query(size_t(heads) * dim);
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = float(int(i * 37 % 31) - 15) / 31.f;
    for (size_t i = 0; i < query.size(); ++i) query[i] = float(int(i * 19 % 23) - 11) / 23.f;
    Device<float> dk(keys.size()), dq(query.size()), ds(blocks);
    dk.put(keys); dq.put(query);
    tqllm_cuda::qsa_score_blocks(dk.p, dq.p, ds.p, blocks, heads, dim, nullptr);
    const auto got = ds.get(blocks);
    for (int b = 0; b < blocks; ++b) {
        double expected = 0.;
        for (int h = 0; h < heads; ++h) {
            double dot = 0.;
            for (int d = 0; d < dim; ++d) dot += double(keys[size_t(b) * dim + d]) * query[size_t(h) * dim + d];
            expected += std::max(dot, 0.);
        }
        if (std::fabs(got[b] - expected) > 2e-5 * std::max(1., expected))
            throw std::runtime_error("QSA block score differs from CPU oracle");
    }
    if (blocks > 1) {
        const int cells = blocks * 4, top_k = std::min(2048, cells);
        tqllm_cuda::QsaSelector selector(cells, 4, top_k);
        Device<int32_t> positions(cells);
        Device<uint8_t> valid(cells);
        const int width = selector.select(ds.p, cells, cells - 1, positions.p, valid.p, nullptr);
        const auto expected = tqllm::qsa_select_visible(got, cells, cells - 1, 4, top_k);
        if (width != int(expected.positions.size()) || positions.get(width) != expected.positions ||
            valid.get(width) != expected.valid)
            throw std::runtime_error("QSA scored selection differs from CPU oracle");
    }
}

static void check_raw_cache(int cells, int ratio, int dim) {
    std::vector<float> keys(size_t(cells) * dim);
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = float(int(i * 17 % 43) - 21) / 43.f;
    Device<float> dk(keys.size()); dk.put(keys);
    std::vector<float> weights(dim);
    for (int d = 0; d < dim; ++d) weights[d] = 1.f + float(d % 7) / 10.f;
    Device<float> dw(weights.size()); dw.put(weights);
    tqllm_cuda::QsaRawKeyCache cache(cells, ratio, dim);
    for (int at = 0; at < cells;) {
        const int chunk = std::min(cells - at, (at % 5) + 1);
        cache.append(dk.p + int64_t(at) * dim, chunk, nullptr);
        cache.normalize_new(dw.p, dim, 10000.f, 1e-6f, nullptr);
        at += chunk;
        if (cache.size() != at || cache.complete_blocks() != at / ratio)
            throw std::runtime_error("QSA raw-key cache size differs");
    }
    auto compare = [&](int complete) {
        // pooled blocks live in a ring of pooled_ring() blocks: the newest pooled_ring() of them are still there
        std::vector<float> got(size_t(complete) * dim), norm(got.size());
        const int pr = cache.pooled_ring(), from = std::max(0, complete - pr);
        for (int b = from; b < complete; ++b)
            ck(cudaMemcpy(got.data() + int64_t(b) * dim, cache.pooled() + int64_t(b % pr) * dim, dim * sizeof(float), cudaMemcpyDeviceToHost));
        if (!norm.empty()) ck(cudaMemcpy(norm.data(), cache.normalized(), norm.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int b = 0; b < complete; ++b) {
            std::vector<float> block(dim);
            for (int d = 0; d < dim; ++d) {
                float expected = keys[(int64_t(b) * ratio) * dim + d];
                for (int r = 1; r < ratio; ++r)
                    expected += keys[(int64_t(b) * ratio + r) * dim + d];
                expected *= 1.f / ratio;
                block[d] = expected;
                if (b >= from && std::fabs(got[int64_t(b) * dim + d] - expected) > 1e-6f)
                    throw std::runtime_error("QSA raw-key pooled value differs");
            }
            double squares = 0.;
            for (float value : block) squares += double(value) * value;
            const double inv = 1. / std::sqrt(squares / dim + 1e-6);
            for (int d = 0; d < dim; ++d) {
                const int other = d < dim / 2 ? d + dim / 2 : d - dim / 2;
                const double angle = double(b * ratio) / std::pow(10000., double(2 * (d % (dim / 2))) / dim);
                const double value = double(block[d]) * inv * weights[d];
                const double paired = double(block[other]) * inv * weights[other];
                const double expected = d < dim / 2 ? value * std::cos(angle) - paired * std::sin(angle)
                                                    : value * std::cos(angle) + paired * std::sin(angle);
                if (std::fabs(norm[int64_t(b) * dim + d] - expected) > 1e-4)
                    throw std::runtime_error("QSA pooled key norm/RoPE differs from CPU oracle");
            }
        }
    };
    compare(cells / ratio);
    if (cells >= ratio + 1) {
        const int keep = ratio - 1;
        cache.truncate(keep);
        for (size_t i = size_t(keep) * dim; i < keys.size(); ++i) keys[i] += .25f;
        dk.put(keys);
        cache.append(dk.p + int64_t(keep) * dim, cells - keep, nullptr);
        cache.normalize_new(dw.p, dim, 10000.f, 1e-6f, nullptr);
        compare(cells / ratio);
    }
}

static std::vector<double> cpu_norm_rope(const std::vector<float> & raw, const std::vector<float> & weight,
                                         int position, float epsilon) {
    const int dim = int(raw.size()), half = dim / 2;
    double sum = 0.;
    for (float v : raw) sum += double(v) * v;
    const double inv = 1. / std::sqrt(sum / dim + epsilon);
    std::vector<double> out(dim);
    for (int d = 0; d < dim; ++d) {
        const int other = d < half ? d + half : d - half;
        const double angle = double(position) / std::pow(10000., double(2 * (d % half)) / dim);
        const double value = double(raw[d]) * inv * weight[d];
        const double paired = double(raw[other]) * inv * weight[other];
        out[d] = d < half ? value * std::cos(angle) - paired * std::sin(angle)
                          : value * std::cos(angle) + paired * std::sin(angle);
    }
    return out;
}

static void check_indexer() {
    constexpr int cells = 14, ratio = 4, top_k = 8, heads = 4, dim = 128;
    std::vector<float> keys(size_t(cells) * dim), query(size_t(heads) * dim), kn(dim), qn(dim);
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = std::sin(float(i * 17 + 3) / 31.f);
    for (size_t i = 0; i < query.size(); ++i) query[i] = std::cos(float(i * 13 + 7) / 19.f);
    for (int d = 0; d < dim; ++d) { kn[d] = 1.f + float(d % 11) / 20.f; qn[d] = 1.f + float(d % 7) / 10.f; }
    Device<float> dk(keys.size()), dq(query.size()), dkn(kn.size()), dqn(qn.size());
    dk.put(keys); dq.put(query); dkn.put(kn); dqn.put(qn);
    tqllm_cuda::QsaIndexer indexer(cells, ratio, top_k, heads, dim, dim, 10000.f, 1e-6f);
    indexer.append(dk.p, 3, dkn.p, nullptr);
    indexer.append(dk.p + int64_t(3) * dim, cells - 3, dkn.p, nullptr);
    auto check = [&](int position) {
        std::vector<float> scores((position + 1) / ratio);
        for (int b = 0; b < int(scores.size()); ++b) {
            std::vector<float> pooled(dim);
            for (int d = 0; d < dim; ++d) {
                pooled[d] = keys[(int64_t(b) * ratio) * dim + d];
                for (int r = 1; r < ratio; ++r)
                    pooled[d] += keys[(int64_t(b) * ratio + r) * dim + d];
                pooled[d] *= 1.f / ratio;
            }
            const auto k = cpu_norm_rope(pooled, kn, b * ratio, 1e-6f);
            double score = 0.;
            for (int h = 0; h < heads; ++h) {
                const std::vector<float> query_head(query.begin() + int64_t(h) * dim,
                                                    query.begin() + int64_t(h + 1) * dim);
                const auto q = cpu_norm_rope(query_head, qn, position, 1e-6f);
                double dot = 0.;
                for (int d = 0; d < dim; ++d) dot += k[d] * q[d];
                score += std::max(dot, 0.);
            }
            scores[b] = float(score);
        }
        const auto expected = tqllm::qsa_select_visible(scores, cells, position, ratio, top_k);
        const auto selected = indexer.select(dq.p, dqn.p, position, nullptr);
        std::vector<int32_t> got(selected.width);
        std::vector<uint8_t> valid(selected.width);
        ck(cudaMemcpy(got.data(), selected.positions, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(valid.data(), selected.valid, valid.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost));
        if (got != expected.positions || valid != expected.valid)
            throw std::runtime_error("QSA indexer output differs from CPU oracle");
    };
    for (int position : {0, 3, 4, 7, 9, 13}) check(position);
    indexer.truncate(5);
    for (size_t i = size_t(5) * dim; i < keys.size(); ++i) keys[i] += .4f;
    dk.put(keys);
    indexer.append(dk.p + int64_t(5) * dim, cells - 5, dkn.p, nullptr);
    check(13);
}

// A kept sequence grown to a larger capacity (Flash-Next prompt cache): an indexer filled from a smaller one (import_from,
// its ring wrapped and its host mirror read) selects exactly what an indexer built at the larger size from the start
// selects, after a cut back past the ring's rollback into a partial block (a snapshot restore) and further appends.
static void check_grow(int cut) {
    constexpr int small = 9000, big = 20000, ratio = 4, top_k = 2048, heads = 4, dim = 128, first = 8500, total = 12000;
    std::vector<float> keys(size_t(total) * dim), query(size_t(heads) * dim), kn(dim), qn(dim);
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = std::sin(float(i % 100003) * 0.37f + float(i / 977) * 0.11f);
    for (size_t i = 0; i < query.size(); ++i) query[i] = std::cos(float(i * 13 + 7) / 19.f);
    for (int d = 0; d < dim; ++d) { kn[d] = 1.f + float(d % 11) / 20.f; qn[d] = 1.f + float(d % 7) / 10.f; }
    Device<float> dk(keys.size()), dq(query.size()), dkn(kn.size()), dqn(qn.size());
    dk.put(keys); dq.put(query); dkn.put(kn); dqn.put(qn);
    tqllm_cuda::QsaIndexer a(small, ratio, top_k, heads, dim, dim, 10000.f, 1e-6f), b(big, ratio, top_k, heads, dim, dim, 10000.f, 1e-6f);
    for (int at = 0; at < first;) {  // chunks of a prefill: the small one's ring wraps
        const int n = std::min(first - at, 1500);
        a.append(dk.p + int64_t(at) * dim, n, dkn.p, nullptr); b.append(dk.p + int64_t(at) * dim, n, dkn.p, nullptr); at += n;
    }
    ck(cudaDeviceSynchronize());
    tqllm_cuda::QsaIndexer c(big, ratio, top_k, heads, dim, dim, 10000.f, 1e-6f);
    c.keys().import_from(a.keys(), a.size(), nullptr);
    ck(cudaDeviceSynchronize());
    if (c.size() != b.size() || c.keys().normalized_blocks() != b.keys().normalized_blocks()) throw std::runtime_error("grown QSA indexer: size differs");
    b.truncate(cut); c.truncate(cut);
    for (int at = cut; at < total;) {  // decode-size and chunk appends
        const int n = std::min(total - at, at < cut + 64 ? 3 : 700);
        b.append(dk.p + int64_t(at) * dim, n, dkn.p, nullptr); c.append(dk.p + int64_t(at) * dim, n, dkn.p, nullptr); at += n;
    }
    for (int position : {cut, cut + 1, 9999, total - 2, total - 1}) {
        const auto sb = b.select(dq.p, dqn.p, position, nullptr);
        std::vector<int32_t> pb(sb.width); std::vector<uint8_t> vb(sb.width);
        ck(cudaMemcpy(pb.data(), sb.positions, pb.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(vb.data(), sb.valid, vb.size(), cudaMemcpyDeviceToHost));
        const auto sc = c.select(dq.p, dqn.p, position, nullptr);
        std::vector<int32_t> pc(sc.width); std::vector<uint8_t> vc(sc.width);
        ck(cudaMemcpy(pc.data(), sc.positions, pc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(vc.data(), sc.valid, vc.size(), cudaMemcpyDeviceToHost));
        if (pb != pc || vb != vc) throw std::runtime_error("grown QSA indexer selects differently at " + std::to_string(position) + " (cut " + std::to_string(cut) + ")");
    }
    const int nb = b.keys().normalized_blocks();
    std::vector<float> nbv(size_t(nb) * dim), ncv(nbv.size());
    ck(cudaMemcpy(nbv.data(), b.keys().normalized(), nbv.size() * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(ncv.data(), c.keys().normalized(), ncv.size() * 4, cudaMemcpyDeviceToHost));
    if (nb != c.keys().normalized_blocks() || std::memcmp(nbv.data(), ncv.data(), nbv.size() * 4)) throw std::runtime_error("grown QSA indexer: normalized keys differ");
}

static void check_gather(int width) {
    constexpr int cells = 2052, heads = 2, dim = 256, row = heads * dim;
    std::vector<__nv_bfloat16> keys(size_t(cells) * row), values(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        keys[i] = __float2bfloat16(float(int(i * 11 % 191) - 95) / 37.f);
        values[i] = __float2bfloat16(float(int(i * 29 % 173) - 86) / 41.f);
    }
    std::vector<int32_t> positions(width);
    std::vector<uint8_t> valid(width);
    for (int i = 0; i < width; ++i) {
        valid[i] = i % 5 != 0;
        positions[i] = valid[i] ? (i * 137) % cells : std::numeric_limits<int32_t>::max();
    }
    Device<__nv_bfloat16> dk(keys.size()), dv(values.size()), outk(size_t(width) * row), outv(size_t(width) * row);
    Device<int32_t> dp(width); Device<uint8_t> dm(width);
    dk.put(keys); dv.put(values); dp.put(positions); dm.put(valid);
    tqllm_cuda::qsa_gather_flat_bf16(dk.p, dv.p, {dp.p, dm.p, width}, outk.p, outv.p,
                                      cells, heads, dim, nullptr);
    const auto gotk = outk.get(size_t(width) * row), gotv = outv.get(size_t(width) * row);
    for (int i = 0; i < width; ++i)
        for (int j = 0; j < row; ++j) {
            const float expected_k = valid[i] ? __bfloat162float(keys[int64_t(positions[i]) * row + j]) : 0.f;
            const float expected_v = valid[i] ? __bfloat162float(values[int64_t(positions[i]) * row + j]) : 0.f;
            if (__bfloat162float(gotk[int64_t(i) * row + j]) != expected_k ||
                __bfloat162float(gotv[int64_t(i) * row + j]) != expected_v)
                throw std::runtime_error("QSA flat KV gather differs from independent row oracle");
        }
    constexpr int attention_heads = 4;
    std::vector<float> query(attention_heads * dim);
    for (size_t i = 0; i < query.size(); ++i) query[i] = std::sin(float(i * 7 + 1) / 29.f);
    Device<float> dq(query.size()), dout(query.size()); dq.put(query);
    tqllm_cuda::qsa_attention_selected(dq.p, outk.p, outv.p, dm.p, dout.p,
                                        width, attention_heads, heads, dim, nullptr);
    const auto actual = dout.get(query.size());
    for (int h = 0; h < attention_heads; ++h) {
        const int kh = h / (attention_heads / heads);
        std::vector<double> scores(width, -INFINITY);
        double maximum = -INFINITY;
        for (int i = 0; i < width; ++i) if (valid[i]) {
            double dot = 0.;
            for (int d = 0; d < dim; ++d)
                dot += double(query[h * dim + d]) * __bfloat162float(keys[(int64_t(positions[i]) * heads + kh) * dim + d]);
            scores[i] = dot / std::sqrt(double(dim));
            maximum = std::max(maximum, scores[i]);
        }
        double denominator = 0.;
        for (int i = 0; i < width; ++i) if (valid[i]) denominator += std::exp(scores[i] - maximum);
        for (int d = 0; d < dim; ++d) {
            double expected = 0.;
            for (int i = 0; i < width; ++i) if (valid[i])
                expected += std::exp(scores[i] - maximum) *
                            __bfloat162float(values[(int64_t(positions[i]) * heads + kh) * dim + d]);
            expected /= denominator;
            if (std::fabs(actual[h * dim + d] - expected) > 2e-4)
                throw std::runtime_error("QSA selected attention differs from CPU softmax oracle");
        }
    }
}

static void check_dense_parity() {
    constexpr int cells = 16, heads = 4, kv_heads = 2, dim = 256;
    std::vector<__nv_bfloat16> keys(cells * kv_heads * dim), values(keys.size());
    std::vector<float> query(heads * dim);
    for (size_t i = 0; i < keys.size(); ++i) {
        keys[i] = __float2bfloat16(std::sin(float(i * 3 + 1) / 17.f));
        values[i] = __float2bfloat16(std::cos(float(i * 7 + 2) / 23.f));
    }
    for (size_t i = 0; i < query.size(); ++i) query[i] = std::sin(float(i * 11 + 5) / 31.f);
    std::vector<int32_t> positions(cells);
    std::vector<uint8_t> valid(cells, 1);
    for (int i = 0; i < cells; ++i) positions[i] = i;
    Device<__nv_bfloat16> dk(keys.size()), dv(values.size()), gk(keys.size()), gv(values.size());
    Device<float> dq(query.size()), selected(query.size()), dense(query.size());
    Device<int32_t> dp(cells); Device<uint8_t> dm(cells);
    dk.put(keys); dv.put(values); dq.put(query); dp.put(positions); dm.put(valid);
    tqllm_cuda::qsa_gather_flat_bf16(dk.p, dv.p, {dp.p, dm.p, cells}, gk.p, gv.p,
                                      cells, kv_heads, dim, nullptr);
    tqllm_cuda::qsa_attention_selected(dq.p, gk.p, gv.p, dm.p, selected.p,
                                        cells, heads, kv_heads, dim, nullptr);
    tqllm_cuda::fn_dense_attention(dq.p, dk.p, dv.p, dense.p, heads, kv_heads, dim, 1, cells - 1, nullptr);
    const auto a = selected.get(query.size()), b = dense.get(query.size());
    for (size_t i = 0; i < a.size(); ++i)
        if (std::fabs(a[i] - b[i]) > 2e-4f)
            throw std::runtime_error("QSA all-selected attention differs from dense attention");
}


// The raw keys in a ring of the newest cells (64 to start, grown on a large append) pool and normalize exactly like a full
// copy of the context, through verify-sized appends, a prefill-sized append that grows the ring, and rollbacks that re-append
// different keys (10-28: the full FP32 copy held ~1 GB of a 128K decode's VRAM)
static void check_raw_ring() {
    const int cells = 5000, ratio = 4, dim = 128;
    std::vector<float> a(size_t(cells) * dim), b(a.size());
    for (size_t i = 0; i < a.size(); ++i) { a[i] = float(int(i * 17 % 43) - 21) / 43.f; b[i] = float(int(i * 29 % 47) - 23) / 47.f; }
    Device<float> da(a.size()), db(b.size()); da.put(a); db.put(b);
    std::vector<float> w(dim); for (int d = 0; d < dim; ++d) w[d] = 1.f + float(d % 7) / 10.f;
    Device<float> dw(w.size()); dw.put(w);
    tqllm_cuda::QsaRawKeyCache full(cells, ratio, dim, cells), ring(cells, ratio, dim, 64);
    auto both = [&](auto f) { f(full); f(ring); };
    int at = 0, step = 0;
    while (at < cells - 800) {
        const int n = step == 40 ? 700 : 1 + step % 8;  // verify blocks, one prefill-sized append
        const float * src = (step % 3 ? da.p : db.p) + int64_t(at) * dim;
        both([&](tqllm_cuda::QsaRawKeyCache & c) { c.append(src, n, nullptr); c.normalize_new(dw.p, dim, 10000.f, 1e-6f, nullptr); });
        at += n;
        if (step % 5 == 4 && at > 8) { const int back = 1 + step % 5; at -= back; both([&](tqllm_cuda::QsaRawKeyCache & c) { c.truncate(at); }); }
        ++step;
    }
    if (ring.ring() >= full.ring() || ring.ring() < 700) throw std::runtime_error("QSA raw-key ring did not stay small or grow for the large append");
    const int blocks = full.complete_blocks();
    if (ring.complete_blocks() != blocks) throw std::runtime_error("QSA raw-key ring block count differs");
    // every normalized block equal; the pooled blocks both rings still hold equal: the newest half of the smaller ring (a
    // block pooled past the final size and cut again by a truncate may have reused the slot of an older, normalized one)
    const int pr = std::min({full.pooled_ring(), ring.pooled_ring(), blocks}) / 2;
    std::vector<float> p1(size_t(pr) * dim), p2(p1.size()), n1(size_t(blocks) * dim), n2(n1.size());
    for (int b = blocks - pr, j = 0; b < blocks; ++b, ++j) {
        ck(cudaMemcpy(p1.data() + int64_t(j) * dim, full.pooled() + int64_t(b % full.pooled_ring()) * dim, dim * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(p2.data() + int64_t(j) * dim, ring.pooled() + int64_t(b % ring.pooled_ring()) * dim, dim * 4, cudaMemcpyDeviceToHost));
    }
    ck(cudaMemcpy(n1.data(), full.normalized(), n1.size() * 4, cudaMemcpyDeviceToHost)); ck(cudaMemcpy(n2.data(), ring.normalized(), n2.size() * 4, cudaMemcpyDeviceToHost));
    if (std::memcmp(p1.data(), p2.data(), p1.size() * 4) || std::memcmp(n1.data(), n2.data(), n1.size() * 4))
        throw std::runtime_error("QSA raw-key ring pooled / normalized keys differ from the full copy");
    std::printf("PASS raw_key_ring (%d blocks, ring %d of %d cells)\n", blocks, ring.ring(), cells);
}

static void check_kv_formats() {
    const auto * f_bf16 = tqllm::kv_format("bf16");
    const auto * f_q8 = tqllm::kv_format("qsa-q8");
    const auto * f_q8q4 = tqllm::kv_format("qsa-q8q4");
    const auto * f_split_q8 = tqllm::kv_format("q8/q8");
    const auto * f_tq3 = tqllm::kv_format("tq3");
    if (!f_bf16->selected_ok() || !f_q8->selected_ok() || !f_q8q4->selected_ok())
        throw std::runtime_error("QSA KV format should report selected_ok() == true");
    if (f_split_q8->selected_ok() || f_tq3->selected_ok())
        throw std::runtime_error("Non-QSA KV format unexpectedly reports selected_ok() == true");
    bool rejected = false;
    try {
        tqllm::KvSelected bad{};
        f_split_q8->attend_selected(bad);
    } catch (const std::runtime_error & e) {
        rejected = std::string(e.what()).find("has no selected-position attention") != std::string::npos;
    }
    if (!rejected) throw std::runtime_error("Unsupported KV format did not reject attend_selected cleanly");

    constexpr int cells = 64, width = 16, heads = 4, kv_heads = 2, dim = 256;
    std::vector<__nv_bfloat16> keys(size_t(cells) * kv_heads * dim), values(keys.size());
    std::vector<float> query(size_t(heads) * dim);
    for (size_t i = 0; i < keys.size(); ++i) {
        keys[i] = __float2bfloat16(std::sin(float(i * 3 + 1) / 19.f));
        values[i] = __float2bfloat16(std::cos(float(i * 5 + 2) / 23.f));
    }
    for (size_t i = 0; i < query.size(); ++i) query[i] = std::sin(float(i * 7 + 3) / 29.f);
    std::vector<int32_t> positions(width);
    std::vector<uint8_t> valid(width, 1);
    for (int i = 0; i < width; ++i) positions[i] = (i * 3) % cells;

    Device<__nv_bfloat16> d_k(keys.size()), d_v(values.size());
    Device<float> d_q(query.size()), out_ref(query.size()), out_fmt(query.size());
    Device<int32_t> d_pos(width); Device<uint8_t> d_val(width);
    d_k.put(keys); d_v.put(values); d_q.put(query); d_pos.put(positions); d_val.put(valid);
    f_bf16->attend_selected({d_k.p, d_v.p, d_q.p, out_ref.p, d_pos.p, d_val.p, width, 1, cells, heads, kv_heads, dim});
    const auto ref = out_ref.get(query.size());

    for (auto [fmt, kk, vk, tol] : {
             std::tuple{f_q8, tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q8, 0.03f},
             std::tuple{f_q8q4, tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, 0.16f},
         }) {
        const size_t kb = fmt->key_bytes(cells, kv_heads, dim), vb = fmt->value_bytes(cells, kv_heads, dim);
        const size_t kr = fmt->key_bytes(1, kv_heads, dim), vr = fmt->value_bytes(1, kv_heads, dim);
        Device<uint8_t> qk(kb), qv(vb);
        tqllm_cuda::qsa_quantize_kv(d_k.p, d_v.p, qk.p, qv.p, kv_heads, dim, cells, 0, kk, vk, nullptr);
        tqllm_cuda::QsaGather gather(cells, kr, vr, 16, width, false);
        gather.run(d_pos.p, d_val.p, 1, width, cells, qk.p, qv.p, nullptr, cells / 2, 0);
        fmt->attend_selected({gather.keys(), gather.values(), d_q.p, out_fmt.p, gather.positions(), d_val.p, width, 1,
                              width + 1, heads, kv_heads, dim});
        const auto got = out_fmt.get(query.size());
        double diff2 = 0., ref2 = 0.;
        for (size_t i = 0; i < got.size(); ++i) {
            diff2 += double(got[i] - ref[i]) * (got[i] - ref[i]);
            ref2 += double(ref[i]) * ref[i];
        }
        const double rel = std::sqrt(diff2 / std::max(ref2, 1e-12));
        if (!std::isfinite(rel) || rel > tol)
            throw std::runtime_error(std::string("QSA quantized KV format ") + fmt->name() + " rel_rms " + std::to_string(rel));
        std::printf("PASS kv_format %s (k_row=%zu v_row=%zu rel_rms=%.4f)\n", fmt->name(), kr, vr, rel);
    }
}

int main() {
    try {
        check_kv_formats();
        check_raw_cache(3, 4, 128);
        check_raw_cache(9, 4, 128);
        check_raw_cache(2051, 4, 128);
        check_raw_ring();
        {   // 3090 VRAM account 11-19: the pooled keys held max_cells / ratio blocks (203 MB over 13 layers at 128K); they are
            // read only to normalize each block once, so a ring of the pending blocks holds them (grown for a prefill chunk)
            tqllm_cuda::QsaRawKeyCache big(131072, 4, 128);
            Device<float> k(size_t(9000) * 128), w(128); std::vector<float> one(128, 1.f); w.put(one);
            ck(cudaMemset(k.p, 0, size_t(9000) * 128 * sizeof(float)));
            big.append(k.p, 8, nullptr); big.normalize_new(w.p, 64, 10000.f, 1e-6f, nullptr);
            if (big.pooled_ring() > 1100) throw std::runtime_error("QSA pooled keys: the ring holds more than the raw ring's blocks");
            big.append(k.p, 9000, nullptr);  // a prefill chunk: 2250 blocks pending at once
            if (big.pooled_ring() < 2250 || big.pooled_ring() >= 131072 / 4) throw std::runtime_error("QSA pooled keys: the ring did not grow to a chunk's pending blocks");
            big.normalize_new(w.p, 64, 10000.f, 1e-6f, nullptr); ck(cudaDeviceSynchronize());
            std::printf("PASS pooled_ring (%d of %d blocks after a 9000-cell append)\n", big.pooled_ring(), 131072 / 4);
        }
        check_indexer();
        check_grow(8500); check_grow(8001); check_grow(8437);
        check_gather(7);
        check_gather(2051);
        check_dense_parity();
        check_scores(1, 4, 128);
        check_scores(2051, 4, 128);
        check_scores(65536, 4, 128);
        constexpr int cells = 2052, ratio = 4, top_k = 2048;
        std::vector<float> scores((cells + ratio - 1) / ratio);
        for (size_t i = 0; i < scores.size(); ++i) scores[i] = float((i * 37) % 101) / 17.f;
        tqllm_cuda::QsaSelector selector(cells, ratio, top_k);
        for (int position : {0, 1, 3, 4, 5, 7, 9, 2047, 2048, 2051})
            check_case(selector, scores, cells, position, ratio, top_k);
        std::fill(scores.begin(), scores.end(), 1.f);
        check_case(selector, scores, cells, 2051, ratio, top_k);
        constexpr int long_cells = 262144;
        std::vector<float> long_scores(long_cells / ratio);
        for (size_t i = 0; i < long_scores.size(); ++i)
            long_scores[i] = float((i * 139) % 1009) / 97.f;
        tqllm_cuda::QsaSelector long_selector(long_cells, ratio, top_k);
        check_case(long_selector, long_scores, long_cells, long_cells - 1, ratio, top_k);
        std::puts("QSA device selector: PASS");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
