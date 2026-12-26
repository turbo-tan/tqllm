// Muse Glimmer --qsa-from (#324): the prompt is read dense, decode and verify rows past the threshold read the indexer's picks,
// and a node of a draft tree reads what the one-token step at its place reads.
#include "muse_engine.hpp"
#include "qsa_select.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {
namespace {
void ok(cudaError_t e, int line = __builtin_LINE()) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(cudaGetErrorString(e)) + " (muse_qsa.cu:" + std::to_string(line) + ")");
}
template <class T> struct Dev {
    T * p = nullptr;
    size_t n;
    explicit Dev(size_t count) : n(count) { ok(cudaMalloc(&p, n * sizeof(T))); }
    explicit Dev(const std::vector<T> & h) : Dev(h.size()) { ok(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    Dev(const Dev &) = delete;
    ~Dev() { cudaFree(p); }
    std::vector<T> get() const {
        std::vector<T> h(n);
        ok(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};
std::vector<float> random_floats(std::mt19937 & rng, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<float> v(n);
    for (auto & x : v) x = u(rng);
    return v;
}

struct Tree {  // siblings at every depth, the nodes not in depth order
    static constexpr int n = 12;
    int par[n] = {-1, 0, 1, 2, 0, 1, 4, 3, 6, 0, 5, 10}, dep[n]{}, tok[n]{};
    uint16_t anc[n]{};
    Tree() {
        for (int i = 0; i < n; ++i) {
            dep[i] = i ? dep[par[i]] + 1 : 0;
            anc[i] = uint16_t((i ? anc[par[i]] : 0) | 1u << i);
            tok[i] = 3 + (i * 17) % 55;
        }
    }
    std::vector<int> path(int node) const {
        std::vector<int> p;
        for (int i = 0; i <= node; ++i) if (anc[node] >> i & 1u) p.push_back(i);
        return p;
    }
    std::vector<uint32_t> tokens(const std::vector<int> & path) const {
        std::vector<uint32_t> t;
        for (int i : path) t.push_back(uint32_t(tok[i]));
        return t;
    }
};

// The selection itself in Muse's shape: a node picks what the last row of its own path picks, in the same order.
int selection_case() {
    constexpr int kCells = 1024, kBudget = 64;
    const Tree tree;
    std::mt19937 rng(324);
    int fails = 0, siblings_differ = 0;
    for (int pos : {99, 202, 515}) {
        const auto keys0 = random_floats(rng, size_t(pos) * 128, -1.f, 1.f), keys = random_floats(rng, tree.n * 128, -1.f, 1.f),
                   queries = random_floats(rng, tree.n * 512, -1.f, 1.f), norm = random_floats(rng, 128, 0.5f, 1.5f);
        const Dev<float> d_keys0(keys0), d_keys(keys), d_queries(queries), d_norm(norm);
        const Dev<int> d_pos(std::vector<int>{pos}), d_dep(std::vector<int>(tree.dep, tree.dep + tree.n)), d_par(std::vector<int>(tree.par, tree.par + tree.n));
        auto index = [&] {
            auto x = std::make_unique<tqllm_cuda::QsaIndexer>(kCells, 4, 2048, 4, 128, 64, 1e7f, 1e-5f);
            x->append(d_keys0.p, pos, d_norm.p, nullptr);
            x->reserve_dpos(16, nullptr);
            return x;
        };
        auto picks = [](const tqllm_cuda::QsaDeviceSelection & sel, int rows) {
            std::vector<int32_t> h(size_t(rows) * size_t(sel.width));
            ok(cudaMemcpy(h.data(), sel.positions, h.size() * 4, cudaMemcpyDeviceToHost));
            return h;
        };
        tqllm_cuda::QsaBatchScratch scratch(16, kCells, 4, kBudget);
        const size_t W = size_t(scratch.width_cap);
        auto x = index();
        const auto got = picks(x->select_batch_tree_dpos(d_queries.p, d_norm.p, d_keys.p, d_pos.p, d_dep.p, d_par.p, d_norm.p,
                                                         kCells - tree.n, tree.n, scratch, nullptr), tree.n);
        for (int node = 0; node < tree.n; ++node) {
            const auto path = tree.path(node);
            const int m = int(path.size());
            std::vector<float> k, q;
            for (int i : path) {
                k.insert(k.end(), keys.begin() + i * 128, keys.begin() + (i + 1) * 128);
                q.insert(q.end(), queries.begin() + i * 512, queries.begin() + (i + 1) * 512);
            }
            const Dev<float> dk(k), dq(q);
            auto y = index();
            y->append_dpos(dk.p, m, d_norm.p, d_pos.p, kCells, nullptr);
            auto want = picks(y->select_batch_dpos(dq.p, d_norm.p, d_pos.p, kCells - m, m, scratch, nullptr), m);
            want.erase(want.begin(), want.begin() + long(size_t(m - 1) * W));
            for (auto & c : want) if (c >= pos) c = pos + path[size_t(c - pos)];  // a node's K/V row
            if (!std::equal(want.begin(), want.end(), got.begin() + long(size_t(node) * W))) {
                std::printf("FAIL [muse_qsa] selection at %d: node %d does not pick what its path picks\n", pos, node);
                ++fails;
            }
        }
        auto set = [&](size_t node) { return std::set<int32_t>(got.begin() + long(node * W), got.begin() + long((node + 1) * W)); };
        siblings_differ += set(1) != set(4) && set(4) != set(9);  // the root's children
    }
    if (siblings_differ != 3) {
        std::puts("FAIL [muse_qsa] selection: siblings pick the same positions, the case tests nothing");
        ++fails;
    }
    return fails;
}

// The indexer's weights are complete on the card however long the copy waits: the copy engine is kept busy, so a convert that does
// not wait for the upload of its rows reads what was in the buffer before.
int load_case() {
    constexpr size_t kRows = 512 * 256, kBusy = size_t(256) << 20;
    std::mt19937 rng(7);
    void * host = nullptr;
    ok(cudaMallocHost(&host, kBusy));
    int fails = 0;
    {
        const Dev<char> sink(kBusy);
        const Dev<__half> out(kRows);
        cudaStream_t busy, stream;
        ok(cudaStreamCreateWithFlags(&busy, cudaStreamNonBlocking));
        ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        for (int round = 0; round < 3; ++round) {
            const auto v = random_floats(rng, kRows, 0.1f, 1.f);
            std::vector<char> rows(kRows * 2);
            std::vector<float> want(kRows);
            for (size_t i = 0; i < kRows; ++i) {
                const __nv_bfloat16 b = __float2bfloat16(v[i]);
                std::memcpy(rows.data() + 2 * i, &b, 2);
                want[i] = __bfloat162float(b);  // FP16 holds it exactly
            }
            for (int i = 0; i < 4; ++i) ok(cudaMemcpyAsync(sink.p, host, kBusy, cudaMemcpyHostToDevice, busy));
            muse_detail::qsa_load_f16(rows, out.p, stream);
            const auto got = out.get();
            size_t bad = 0;
            for (size_t i = 0; i < kRows; ++i) bad += __half2float(got[i]) != want[i];
            if (bad) {
                std::printf("FAIL [muse_qsa] weights: %zu of %zu values were converted before they were on the card\n", bad, kRows);
                ++fails;
            }
            ok(cudaStreamSynchronize(busy));
        }
        cudaStreamDestroy(busy), cudaStreamDestroy(stream);
    }
    cudaFreeHost(host);
    return fails;
}

// Picks come in score order. The same 8191 keys in another order: how far apart the results of the decode attention are, as a share
// of the largest output of the head.
float order_case(int bits) {
    constexpr int kKeys = 8191, kHeads = 32, kKv = 2, kDim = 128;
    std::mt19937 rng{unsigned(bits)};
    const size_t row = bits == 16 ? kKv * 256 : bits == 8 ? kKv * 128 : kKv * 64, scales = kKv * 4;
    auto bf = [&](size_t n, float a) {
        std::vector<__nv_bfloat16> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16(random_floats(rng, 1, -a, a)[0]);
        return v;
    };
    std::vector<char> k(kKeys * row), v(kKeys * row), pk(k.size()), pv(v.size());
    if (bits == 16) {
        const auto a = bf(k.size() / 2, 1.f), b = bf(v.size() / 2, 1.f);
        std::memcpy(k.data(), a.data(), k.size()), std::memcpy(v.data(), b.data(), v.size());
    } else {
        for (auto * x : {&k, &v}) for (auto & c : *x) c = char(rng());
    }
    std::vector<__half> s(kKeys * scales, __float2half(bits == 8 ? 0.008f : 0.12f));
    std::vector<int> order(kKeys);
    for (int i = 0; i < kKeys; ++i) order[size_t(i)] = i;
    std::shuffle(order.begin(), order.end(), rng);
    for (size_t i = 0; i < kKeys; ++i) {
        std::memcpy(&pk[i * row], &k[size_t(order[i]) * row], row);
        std::memcpy(&pv[i * row], &v[size_t(order[i]) * row], row);
    }
    const Dev<__nv_bfloat16> q(bf(kHeads * kDim, 1.f)), gate(std::vector<__nv_bfloat16>(kHeads * kDim, __float2bfloat16(20.f)));
    const Dev<char> dk(k), dv(v), dpk(pk), dpv(pv);
    const Dev<__half> ds(s);
    const Dev<int> last(std::vector<int>{kKeys - 1});
    const Dev<float> part(size_t(kHeads) * tqllm_muse::kAttnDecodeMaxSplits * tqllm_muse::kAttnDecodeSplitStride);
    auto run = [&](const Dev<char> & keys, const Dev<char> & values) {
        const Dev<__nv_bfloat16> out(kHeads * kDim);
        tqllm_muse::attention_hd128_gated_quant(q.p, keys.p, values.p, ds.p, ds.p, bits, bits, gate.p, kHeads * kDim, out.p, part.p, last.p, 1, kKeys,
                                                kHeads, kKv, 1.f / std::sqrt(float(kDim)), tqllm_muse::PrepOut::Bf16, nullptr);
        return out.get();
    };
    const auto a = run(dk, dv), b = run(dpk, dpv);
    float worst = 0.f;
    for (int h = 0; h < kHeads; ++h) {
        float top = 0.f, diff = 0.f;
        for (int i = h * kDim; i < (h + 1) * kDim; ++i) {
            const float x = __bfloat162float(a[size_t(i)]), y = __bfloat162float(b[size_t(i)]);
            top = std::max(top, std::fabs(x)), diff = std::max(diff, std::fabs(x - y));
        }
        worst = std::max(worst, top > 0.f ? diff / top : INFINITY);
    }
    return worst;
}

// Direct indirect-picks attention must match gather-into-contiguous + rows=1 attention bit-for-bit across all
// 9 (k_bits, v_bits) pairs, all 4 PrepOut modes, partial/interleaved row_mask (leaving masked-off outputs untouched
// and never reading masked-off picks), odd pick_width, multi-chunk rows > 16, gqa > 64, and CUDA graph capture/replay.
int direct_vs_gathered_case() {
    using tqllm_muse::PrepOut;
    constexpr int kDim = 128;
    constexpr int kCacheLen = 4608;
    std::mt19937 rng(202604);
    int fails = 0;

    auto row_bytes = [](int bits, int n_kv) -> std::pair<size_t, size_t> {
        return bits == 16 ? std::pair<size_t, size_t>{size_t(n_kv) * 256u, 0u}
                          : std::pair<size_t, size_t>{size_t(n_kv) * (bits == 8 ? 128u : 64u), size_t(n_kv) * 8u};
    };
    auto rand_bf16 = [&](size_t n, float a) {
        std::vector<__nv_bfloat16> v(n);
        std::uniform_real_distribution<float> u(-a, a);
        for (auto & x : v) x = __float2bfloat16(u(rng));
        return v;
    };
    auto make_plane = [&](int bits, int n_kv, std::vector<char> & raw, std::vector<__half> & scales) {
        const auto rb = row_bytes(bits, n_kv);
        raw.resize(size_t(kCacheLen) * rb.first);
        if (bits == 16) {
            const auto bf = rand_bf16(raw.size() / 2u, 1.f);
            std::memcpy(raw.data(), bf.data(), raw.size());
            scales.clear();
        } else {
            for (char & c : raw) c = char(rng());
            scales.resize(size_t(kCacheLen) * (rb.second / sizeof(__half)));
            std::uniform_real_distribution<float> us(bits == 8 ? 0.004f : 0.06f, bits == 8 ? 0.015f : 0.18f);
            for (__half & h : scales) h = __float2half(us(rng));
        }
    };

    auto run_config = [&](const char * label, int k_bits, int v_bits, int n_head, int n_kv,
                          int rows, int width, uint32_t row_mask, PrepOut mode, bool test_graph,
                          size_t gate_extra = 128u, int seq_hint_override = -1, bool stress_dups = false) {
        const size_t qd = size_t(n_head) * kDim;
        const size_t gate_stride = qd + gate_extra;
        const auto kb = row_bytes(k_bits, n_kv), vb = row_bytes(v_bits, n_kv);

        std::vector<char> hk, hv;
        std::vector<__half> hks, hvs;
        make_plane(k_bits, n_kv, hk, hks);
        make_plane(v_bits, n_kv, hv, hvs);
        const auto hq = rand_bf16(size_t(rows) * qd, 1.f);
        const auto hgate = rand_bf16(size_t(rows) * gate_stride, 2.f);

        auto gen_picks = [&](bool dups) {
            std::vector<int32_t> hp(size_t(rows) * size_t(width), -999999);
            std::uniform_int_distribution<int32_t> upos(0, kCacheLen - 1);
            int active_seen = 0;
            for (int r = 0; r < rows; ++r) {
                if (row_mask != 0xffffffffu && !((row_mask >> r) & 1u)) continue;
                int32_t * row_p = hp.data() + size_t(r) * size_t(width);
                if (dups && active_seen == 0) {
                    const int32_t single = upos(rng);
                    for (int w = 0; w < width; ++w) row_p[w] = single;
                } else if (dups && active_seen == 1) {
                    for (int w = 0; w < width;) {
                        const int32_t p = upos(rng);
                        const int run = std::min(width - w, 2 + int(rng() % 4u));
                        for (int k = 0; k < run; ++k) row_p[w++] = p;
                    }
                } else {
                    for (int w = 0; w < width; ++w) row_p[w] = upos(rng);
                }
                ++active_seen;
            }
            return hp;
        };
        const auto hpicks = gen_picks(stress_dups);

        const Dev<__nv_bfloat16> dq(hq), dgate(hgate);
        const Dev<char> dkc(hk), dvc(hv);
        const Dev<__half> dks(hks.empty() ? std::vector<__half>(1, __float2half(1.f)) : hks);
        const Dev<__half> dvs(hvs.empty() ? std::vector<__half>(1, __float2half(1.f)) : hvs);
        const __half * p_ks = kb.second ? dks.p : nullptr;
        const __half * p_vs = vb.second ? dvs.p : nullptr;
        const Dev<int32_t> dpicks(hpicks);
        const Dev<int> dlast(std::vector<int>{width - 1});
        const Dev<float> dpart(size_t(tqllm_muse::kAttnSplitScratchRows) * size_t(n_head) *
                               size_t(tqllm_muse::kAttnDecodeMaxSplits) * size_t(tqllm_muse::kAttnDecodeSplitStride));

        const size_t out_bytes = size_t(rows) * qd * sizeof(uint16_t);
        const Dev<uint8_t> dout_ref(out_bytes), dout_dir(out_bytes);
        const Dev<char> dgk(size_t(width) * kb.first), dgv(size_t(width) * vb.first);
        const Dev<char> dgks(std::max<size_t>(1u, size_t(width) * kb.second));
        const Dev<char> dgvs(std::max<size_t>(1u, size_t(width) * vb.second));
        const float scale = 1.f / std::sqrt(float(kDim));
        const int seq_arg = (seq_hint_override >= 0) ? seq_hint_override : width;

        auto compute_ref = [&] {
            ok(cudaMemset(dout_ref.p, 0xA5, out_bytes));
            for (int r = 0; r < rows; ++r) {
                if (row_mask != 0xffffffffu && !((row_mask >> r) & 1u)) continue;
                const int32_t * rp = dpicks.p + size_t(r) * size_t(width);
                tqllm_cuda::qsa_gather_rows(dkc.p, rp, width, int(kb.first), dgk.p, nullptr);
                tqllm_cuda::qsa_gather_rows(dvc.p, rp, width, int(vb.first), dgv.p, nullptr);
                if (kb.second) tqllm_cuda::qsa_gather_rows(p_ks, rp, width, int(kb.second), dgks.p, nullptr);
                if (vb.second) tqllm_cuda::qsa_gather_rows(p_vs, rp, width, int(vb.second), dgvs.p, nullptr);
                // Poison dpart with positive float (+0.747f) so unwritten empty splits corrupt output.
                ok(cudaMemset(dpart.p, 0x3F, dpart.n * sizeof(float)));
                tqllm_muse::attention_hd128_gated_quant(
                    dq.p + size_t(r) * qd, dgk.p, dgv.p,
                    kb.second ? reinterpret_cast<const __half *>(dgks.p) : nullptr,
                    vb.second ? reinterpret_cast<const __half *>(dgvs.p) : nullptr,
                    k_bits, v_bits, dgate.p + size_t(r) * gate_stride, gate_stride,
                    dout_ref.p + size_t(r) * qd * sizeof(uint16_t), dpart.p, dlast.p,
                    1, width, n_head, n_kv, scale, mode, nullptr);
            }
            ok(cudaDeviceSynchronize());
            return dout_ref.get();
        };
        auto check_sentinel = [&](const std::vector<uint8_t> & got, const char * tag) {
            for (int r = 0; r < rows; ++r) {
                if (row_mask == 0xffffffffu || ((row_mask >> r) & 1u)) continue;
                const size_t base = size_t(r) * qd * sizeof(uint16_t);
                const size_t len = qd * sizeof(uint16_t);
                for (size_t i = 0; i < len; ++i) {
                    if (got[base + i] != 0xA5u) {
                        std::printf("FAIL [muse_qsa] direct_vs_gathered (%s/%s): masked-off row %d overwritten at byte %zu\n",
                                    label, tag, r, i);
                        ++fails;
                        break;
                    }
                }
            }
        };

        const auto href = compute_ref();
        ok(cudaMemset(dout_dir.p, 0xA5, out_bytes));
        ok(cudaMemset(dpart.p, 0x3F, dpart.n * sizeof(float)));
        tqllm_muse::attention_hd128_gated_quant(
            dq.p, dkc.p, dvc.p, p_ks, p_vs, k_bits, v_bits, dgate.p, gate_stride,
            dout_dir.p, dpart.p, nullptr, rows, seq_arg, n_head, n_kv, scale, mode, nullptr,
            nullptr, nullptr, dpicks.p, width, row_mask);
        ok(cudaDeviceSynchronize());

        const auto hdir = dout_dir.get();
        if (std::memcmp(href.data(), hdir.data(), out_bytes) != 0) {
            size_t bad = 0;
            for (size_t i = 0; i < out_bytes; ++i) bad += (href[i] != hdir[i]);
            std::printf("FAIL [muse_qsa] direct_vs_gathered (%s): %zu/%zu bytes differ (k=%d v=%d rows=%d W=%d mask=0x%x mode=%d)\n",
                        label, bad, out_bytes, k_bits, v_bits, rows, width, row_mask, int(mode));
            ++fails;
        }
        check_sentinel(hdir, "eager");

        if (test_graph) {
            cudaStream_t gs = nullptr;
            ok(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
            const Dev<uint8_t> dout_g(out_bytes);
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            ok(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
            tqllm_muse::attention_hd128_gated_quant(
                dq.p, dkc.p, dvc.p, p_ks, p_vs, k_bits, v_bits, dgate.p, gate_stride,
                dout_g.p, dpart.p, nullptr, rows, seq_arg, n_head, n_kv, scale, mode, gs,
                nullptr, nullptr, dpicks.p, width, row_mask);
            ok(cudaStreamEndCapture(gs, &graph));
            ok(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            // Replay 1: initial picks with poisoned dpart and output.
            ok(cudaMemsetAsync(dout_g.p, 0xA5, out_bytes, gs));
            ok(cudaMemsetAsync(dpart.p, 0x3F, dpart.n * sizeof(float), gs));
            ok(cudaGraphLaunch(exec, gs));
            ok(cudaStreamSynchronize(gs));
            const auto hg1 = dout_g.get();
            if (std::memcmp(href.data(), hg1.data(), out_bytes) != 0) {
                std::printf("FAIL [muse_qsa] direct_vs_gathered (%s): CUDA graph replay 1 differs\n", label);
                ++fails;
            }
            check_sentinel(hg1, "graph1");
            // Replay 2: mutate picks in-place (as select_batch*_dpos does) and verify updated picks take effect.
            const auto hpicks2 = gen_picks(false);
            ok(cudaMemcpy(dpicks.p, hpicks2.data(), hpicks2.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            const auto href2 = compute_ref();
            ok(cudaMemsetAsync(dout_g.p, 0xA5, out_bytes, gs));
            ok(cudaMemsetAsync(dpart.p, 0x3F, dpart.n * sizeof(float), gs));
            ok(cudaGraphLaunch(exec, gs));
            ok(cudaStreamSynchronize(gs));
            const auto hg2 = dout_g.get();
            if (std::memcmp(href2.data(), hg2.data(), out_bytes) != 0) {
                std::printf("FAIL [muse_qsa] direct_vs_gathered (%s): CUDA graph replay 2 (mutated picks) differs\n", label);
                ++fails;
            }
            if (std::memcmp(href.data(), hg2.data(), out_bytes) == 0) {
                std::printf("FAIL [muse_qsa] direct_vs_gathered (%s): CUDA graph replay 2 ignored mutated picks\n", label);
                ++fails;
            }
            check_sentinel(hg2, "graph2");
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            cudaStreamDestroy(gs);
        }
    };

    // Guard & boundary-contract checks for both attention_hd128_gated (16/16) and launch_attn_hd128_quant (4/4).
    for (int bits : {16, 4}) {
        constexpr int n_head = 32, n_kv = 2, rows = 4, width = 8;
        const size_t qd = size_t(n_head) * kDim;
        const size_t out_bytes = size_t(rows) * qd * sizeof(uint16_t);
        const auto rb = row_bytes(bits, n_kv);
        const Dev<__nv_bfloat16> dq(size_t(rows) * qd), dgate(size_t(rows) * qd);
        const Dev<char> dkc(size_t(16) * rb.first), dvc(size_t(16) * rb.first);
        const Dev<__half> dks(std::max<size_t>(1u, size_t(16) * (rb.second / sizeof(__half))));
        const Dev<__half> dvs(std::max<size_t>(1u, size_t(16) * (rb.second / sizeof(__half))));
        const Dev<int32_t> bad_picks(std::vector<int32_t>(size_t(rows) * size_t(width), -999999));
        const Dev<float> dpart(size_t(tqllm_muse::kAttnSplitScratchRows) * size_t(n_head) *
                               size_t(tqllm_muse::kAttnDecodeMaxSplits) * size_t(tqllm_muse::kAttnDecodeSplitStride));
        const Dev<uint8_t> dout(out_bytes);
        const __half * p_ks = rb.second ? dks.p : nullptr;
        const __half * p_vs = rb.second ? dvs.p : nullptr;
        const float scale = 1.f / std::sqrt(float(kDim));

        bool threw = false;
        try {
            tqllm_muse::attention_hd128_gated_quant(
                dq.p, dkc.p, dvc.p, p_ks, p_vs, bits, bits, dgate.p, qd, dout.p, dpart.p, nullptr,
                33, width, n_head, n_kv, scale, PrepOut::Bf16, nullptr, nullptr, nullptr, bad_picks.p, width, 1u);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        if (!threw) {
            std::printf("FAIL [muse_qsa] guard (bits=%d): rows=33 with picks did not throw invalid_argument\n", bits);
            ++fails;
        }
        // No-op guards: row_mask==0, high-bits-only row_mask, pick_width==0, rows==0 must not read bad_picks or touch dout.
        struct NoOp { int r; int w; uint32_t m; const char * name; };
        for (const NoOp & c : {NoOp{rows, width, 0u, "mask0"}, NoOp{rows, width, 0xF0u, "highbits"},
                               NoOp{rows, 0, 0xffffffffu, "width0"}, NoOp{0, width, 0xffffffffu, "rows0"}}) {
            ok(cudaMemset(dout.p, 0xA5, out_bytes));
            tqllm_muse::attention_hd128_gated_quant(
                dq.p, dkc.p, dvc.p, p_ks, p_vs, bits, bits, dgate.p, qd, dout.p, dpart.p, nullptr,
                c.r, width, n_head, n_kv, scale, PrepOut::Bf16, nullptr, nullptr, nullptr, bad_picks.p, c.w, c.m);
            ok(cudaDeviceSynchronize());
            const auto got = dout.get();
            if (std::any_of(got.begin(), got.end(), [](uint8_t b) { return b != 0xA5u; })) {
                std::printf("FAIL [muse_qsa] guard (bits=%d, %s): no-op launch overwrote output\n", bits, c.name);
                ++fails;
            }
        }
    }

    // All 9 (k_bits, v_bits) pairs with partial interleaved row_mask and odd width.
    const int bits_list[3] = {16, 8, 4};
    for (int kb : bits_list) {
        for (int vb : bits_list) {
            run_config("9-pair-mask", kb, vb, 32, 2, 8, 67, 0x5Au, PrepOut::Bf16, kb == vb && kb != 8);
        }
    }
    // All 4 PrepOut modes on BF16 and Q4/Q4 (including contiguous gate_stride==qd and non-16B gate_stride==qd+4).
    for (PrepOut mode : {PrepOut::Bf16, PrepOut::F16Plain, PrepOut::F16Tq3Rot32, PrepOut::F16Tq4Rot128}) {
        run_config("modes-bf16", 16, 16, 32, 2, 6, 95, 0x2Du, mode, false, 0u);
        run_config("modes-q4q4", 4, 4, 32, 2, 6, 95, 0x2Du, mode, false, 4u);
    }
    // Tiny pick_width edge cases (1, 15, 31, 32) exercising empty splits (t_first >= t_end) and single-tile boundaries.
    for (int w : {1, 15, 31, 32}) {
        run_config("tiny-bf16", 16, 16, 32, 2, 4, w, 0xAu, PrepOut::Bf16, false);
        run_config("tiny-q4q4", 4, 4, 32, 2, 4, w, 0xAu, PrepOut::F16Tq4Rot128, false);
    }
    // Full QSA width 4095 (non-multiple of 32, 24 splits), rows=1 and rows=16 with partial mask + mismatched seq_hint.
    run_config("w4095-r1-bf16", 16, 16, 32, 2, 1, 4095, 0x1u, PrepOut::Bf16, false, 128u, 99999);
    run_config("w4095-r16-bf16", 16, 16, 32, 2, 16, 4095, 0xA55Au, PrepOut::F16Tq4Rot128, true);
    run_config("w4095-r16-q8q4", 8, 4, 32, 2, 16, 4095, 0xA55Au, PrepOut::F16Tq3Rot32, false);
    // Multi-chunk rows > 16: both chunks + graph replay, chunk 0 masked off, chunk 1 masked off, and max rows=32.
    run_config("chunk20-both-bf16", 16, 16, 32, 2, 20, 131, 0x000D5001u, PrepOut::Bf16, true);
    run_config("chunk20-hi-q4q4", 4, 4, 32, 2, 20, 131, 0x000F0000u, PrepOut::F16Plain, false);
    run_config("chunk20-lo-q8q8", 8, 8, 32, 2, 20, 131, 0x00005001u, PrepOut::Bf16, false);
    run_config("max32-edges-bf16", 16, 16, 32, 2, 32, 65, 0x80000001u, PrepOut::Bf16, false);
    run_config("max32-all-q4q4", 4, 4, 32, 2, 32, 65, 0xffffffffu, PrepOut::F16Plain, false);
    // Non-multiple-of-8/16 gqa (lane-divergent act0/act1) and q_blocks_per_row > 1 with n_kv > 1.
    run_config("gqa5-w15-bf16", 16, 16, 40, 8, 4, 15, 0xDu, PrepOut::Bf16, false);
    run_config("gqa12-w15-q4q4", 4, 4, 24, 2, 4, 15, 0xDu, PrepOut::F16Tq4Rot128, false);
    run_config("gqa20-bf16", 16, 16, 40, 2, 4, 71, 0xBu, PrepOut::Bf16, false);
    run_config("gqa70-kv2-bf16", 16, 16, 140, 2, 4, 99, 0xBu, PrepOut::Bf16, false);
    run_config("gqa70-kv2-q8q8", 8, 8, 140, 2, 4, 99, 0xBu, PrepOut::F16Tq4Rot128, false);
    // Deterministic duplicate picks stress (single repeated slot + repeated runs across tile/split boundaries).
    run_config("dups-bf16", 16, 16, 32, 2, 4, 131, 0xFu, PrepOut::Bf16, false, 128u, -1, true);
    run_config("dups-q4q4", 4, 4, 32, 2, 4, 131, 0xFu, PrepOut::Bf16, false, 128u, -1, true);

    return fails;
}
}  // namespace

// dir: muse_mini_qsa.gguf (indexers on its global layer) and the drafter of run_muse15_sampled_spec_case
int run_muse_qsa_case(const std::filesystem::path & dir) {
    constexpr uint32_t kContext = 12288, kVocab = 64;
    const GgufFile f = gguf_open((dir / "muse_mini_qsa.gguf").string());
    int fails = 0;
    auto check = [&](bool ok, const std::string & what) {
        if (ok) return;
        std::printf("FAIL [muse_qsa] %s\n", what.c_str());
        ++fails;
    };
    fails += selection_case();
    fails += load_case();
    fails += direct_vs_gathered_case();
    // Attention returns BF16, whose step is up to 2^-7 of a value: the same keys in another order may land one step apart (measured
    // on random keys: 0.0065 of the head's largest output), and no tolerance below the step can hold for the picks' order.
    constexpr float kStep = 1.f / 128;
    for (int bits : {16, 8, 4}) {
        const float w = order_case(bits);
        check(w <= kStep, std::to_string(bits) + "-bit K/V: another key order changes attention by " + std::to_string(w) + " of its largest output");
    }
    const MuseQsaRule rule{4096, 4092};
    check(rule.sparse_rows(0, 1, false) == 0 && rule.sparse_rows(4094, 1, false) == 0 && rule.sparse_rows(4095, 1, false) == 1, "rule: from");
    check(rule.sparse_rows(4090, 8, false) == 0xe0 && rule.sparse_rows(4090, 8, true) == 0, "rule: a block across the threshold, a prompt");
    check(MuseQsaRule{4096, 8188}.sparse_rows(8000, 1, false) == 0, "rule: never fewer keys than the budget");
    const Tree tree;
    check(rule.sparse_rows(4093, tree.n, false, tree.dep) == 0xdec && MuseQsaRule{}.sparse_rows(4093, tree.n, false, tree.dep) == 0,
          "rule: tree nodes go by their depth");

    std::vector<uint32_t> text(9000);
    for (size_t i = 0; i < text.size(); ++i) text[i] = uint32_t(1 + (i * 7 + i / 5 + i * i / 97) % 58);
    auto prompt = [&](size_t n) { return std::vector<uint32_t>(text.begin(), text.begin() + long(n)); };
    auto logits = [&](Engine & e, int n) {
        std::vector<float> h(size_t(n) * kVocab);
        ok(cudaMemcpy(h.data(), e.verify_logits(), h.size() * 4, cudaMemcpyDeviceToHost));
        return h;
    };
    auto block = [&](Engine & e, const uint32_t * t, uint32_t pos, int n) {  // logits of n verify rows at pos
        std::vector<uint32_t> next(static_cast<size_t>(n));
        e.verify(t, n, pos, next.data());
        return logits(e, n);
    };
    auto rows = [&](Engine & e, uint32_t pos, int n) { return block(e, text.data() + pos, pos, n); };  // ... of `text`
    auto worst = [](const std::vector<float> & a, const std::vector<float> & b) {
        float w = a.size() == b.size() && !a.empty() ? 0.f : INFINITY;
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) w = std::max(w, std::fabs(a[i] - b[i]));
        return w;
    };
    MuseQsaRule & over = muse_qsa_override();
    struct Reset { MuseQsaRule & r; ~Reset() { r = {-1, 4092}; } } reset{over};
    for (const char * kv : {"bf16", "q8/q8", "q4/q4", "bf16/q4"}) {
        const std::string tag = std::string(kv) + ": ";
        auto make = [&](int from) { return make_muse_engine_gguf(f, "", kContext, "", kv, false, {}, {}, false, 1, 0, from); };
        auto dense = make(0), sparse = make(4096);
        // the row that sees exactly budget + 3 keys picks all of them (budget 8188: the wide top-k)
        dense->prefill_state(prompt(8190), 0), sparse->prefill_state(prompt(8190), 0);
        over = {4096, 8188};
        const auto full = rows(*dense, 8190, 1);
        const float same = worst(full, rows(*sparse, 8190, 1));  // the same keys in another order: kStep above
        const float top = worst(full, std::vector<float>(full.size()));  // half a step of the largest logit; measured: 0.0062 to 0.0077 of 3.16
        check(same <= top * kStep / 2, tag + "all keys picked: differs from dense by " + std::to_string(same) + ", largest logit " + std::to_string(top));
        over = {4096, 64};
        const float few = worst(full, rows(*sparse, 8190, 1));
        check(few > 10 * same && few > 0.05f, tag + "64 positions: the row is not sparse, " + std::to_string(few));
        std::printf("muse_qsa %s: all keys %.6f, 64 positions %.6f from dense\n", kv, double(same), double(few));
        over = {-1, 4092};
        // verify rows = single steps, also in a block across the threshold, and after rejected drafts
        for (uint32_t pos : {4090u, 8190u}) {
            sparse->prefill_state(prompt(pos), 0);
            const auto block = rows(*sparse, pos, 8);
            std::vector<float> steps;
            for (uint32_t i = 0; i < 8; ++i) {
                const auto one = rows(*sparse, pos + i, 1);
                steps.insert(steps.end(), one.begin(), one.end());
            }
            const float w = worst(block, steps);
            check(w == 0.f, tag + "verify rows at " + std::to_string(pos) + " differ from steps by " + std::to_string(w));
        }
        // captured graphs: the third and later runs of the same shape replay
        std::vector<float> first;
        for (int i = 0; i < 4; ++i) {
            const auto r = rows(*sparse, 8190, 4);
            if (i == 0) first = r;
            check(worst(first, r) == 0.f, tag + "run " + std::to_string(i) + " of the same block differs");
        }
        // Draft trees: every node has the bits of a chain of its ancestors, and after an acceptance the next rows have the bits they
        // have without the tree. Few keys, so that a wrong key changes the picks. From pos + 3: only the deeper nodes are sparse.
        if (!has_mma_m16n8()) continue;
        auto & tree_eng = dynamic_cast<muse_detail::MuseEngine &>(*sparse);
        auto chain = make(4096);
        for (uint32_t pos : {99u, 130u, 164u}) for (int from : {0, 64, int(pos) + 3}) {
            over = {from, 64};
            sparse->prefill_state(prompt(pos), 0), chain->prefill_state(prompt(pos), 0);
            const std::string at = tag + "tree at " + std::to_string(pos) + " from " + std::to_string(from) + ": ";
            for (const std::vector<int> & kept : {std::vector<int>{0}, {0, 1, 2}, {0, 4, 6}, {0, 1, 5, 10}, {0, 9}}) {
                uint32_t next[Tree::n];
                tree_eng.verify_tree(tree.tok, tree.dep, tree.anc, tree.n, pos, next);
                const auto nodes = logits(*sparse, tree.n);
                for (int node : {3, 7, 8, 9, 11}) {  // the leaves and the longest path's inner nodes
                    const auto path = tree.path(node);
                    const auto want = block(*chain, tree.tokens(path).data(), pos, int(path.size()));
                    for (size_t d = 0; d < path.size(); ++d) {
                        const float * a = nodes.data() + size_t(path[d]) * kVocab, * b = want.data() + d * kVocab;
                        check(std::equal(a, a + kVocab, b), at + "node " + std::to_string(path[d]) + " differs from its chain");
                    }
                }
                const int m = int(kept.size());
                tree_eng.compact_tree_state(0, pos, kept.data(), m, false);
                block(*chain, tree.tokens(kept).data(), pos, m);
                const float w = worst(rows(*sparse, pos + uint32_t(m), 8), rows(*chain, pos + uint32_t(m), 8));
                check(w == 0.f, at + "rows after " + std::to_string(m) + " accepted nodes differ by " + std::to_string(w));
            }
        }
        over = {-1, 4092};
    }
    // the text with the drafter (chains, then trees) = without it, as with dense attention; the short prompt crosses the threshold
    const std::string drafter = (dir / "muse15_bf16_dflash_hf").string();
    struct Text { int from; MuseQsaRule rule; size_t prompt; float temperature; };
    for (const Text & c : {Text{0, {-1, 4092}, 5000, 0.f}, Text{4096, {-1, 4092}, 5000, 0.f}, Text{4096, {110, 64}, 70, 0.f}, Text{4096, {110, 64}, 70, 0.8f}}) {
        over = c.rule;
        uint64_t stats[5]{};
        auto generate = [&](const std::string & draft, bool trees) {
            auto e = make_muse_engine_gguf(f, "", kContext, draft, "bf16", false, {}, {}, false, 1, 0, c.from);
            e->set_ignore_eos(true);
            e->set_tree(trees);
            e->set_sampling(c.temperature, 0.95f, 12, 42, 0.f);
            e->spec_begin(prompt(c.prompt), 96, 0);
            while (e->spec_advance()) {}
            return e->spec_finish(stats);
        };
        const auto plain = generate("", false);
        for (bool trees : {false, true}) {
            const auto drafted = generate(drafter, trees);
            const size_t at = size_t(std::mismatch(plain.begin(), plain.end(), drafted.begin(), drafted.end()).first - plain.begin());
            check(plain.size() == 96 && drafted == plain && stats[1] > 0, "from " + std::to_string(c.from) + ", prompt " + std::to_string(c.prompt) +
                  (trees ? ", trees" : ", chains") + ": the text with the drafter differs at token " + std::to_string(at) + " of " + std::to_string(plain.size()));
            std::printf("muse_qsa text from %d prompt %zu T %.1f %s: %llu steps, %llu of %llu drafts accepted\n", c.from, c.prompt, double(c.temperature),
                        trees ? "trees" : "chains", (unsigned long long)stats[0], (unsigned long long)stats[2], (unsigned long long)stats[1]);
        }
    }
    // --prompt-cache: the next message leaves the chat where the last answer began. The indexer goes back with it, also into the
    // middle of a key block (4 n + 3 keys) that its ring no longer holds. The rows after it have the bits they have after a short
    // answer. Few picks, so that one wrong block key changes them.
    over = {64, 64};
    for (const std::string & draft : {std::string(), drafter}) {
        auto e = make_muse_engine_gguf(f, "", kContext, draft, "bf16", false, {}, {}, false, 1, 0, 4096);
        e->set_prompt_cache(true);
        e->set_ignore_eos(true);
        for (const uint32_t n : {71u, 83u, 95u, 107u, 119u, 131u}) {
            const auto first = prompt(n), second = prompt(n + 1);
            std::vector<float> after[3];
            const uint32_t answers[] = {2, 90, 4400};
            for (int k = 0; k < 3; ++k) {
                e->spec_abort(0);
                e->spec_begin(first, answers[k], 0);
                while (e->spec_advance()) {}
                e->spec_finish(nullptr);
                check(e->prefix_reuse(0, second) == n, "follow-up turn: " + std::to_string(n) + " tokens are kept");
                e->spec_begin(second, 32, 0);
                after[k] = rows(*e, n + 1, 8);
            }
            for (int k : {1, 2}) {
                const float w = worst(after[0], after[k]);
                check(w == 0.f, "follow-up turn at " + std::to_string(n) + " after an answer of " + std::to_string(answers[k]) + ": rows differ by " + std::to_string(w));
            }
        }
    }
    over = {-1, 4092};
    std::printf("muse_qsa: -> %s\n", fails ? "FAIL" : "PASS");
    return fails;
}

}  // namespace tqllm
