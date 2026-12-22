// A bank whose experts differ in trellis width, up and down independently (padded slots, x3_record.hpp): whatever moves an
// expert (evictions, host tier with copy-back, a bank rebuilt smaller and larger, transient scratch, clear), its slot runs
// with its own width. Every output equals a bank that holds all experts, bit for bit.
#include "device_caps.hpp"
#include "host_expert_tier.hpp"
#include "tq3_expert_cache.hpp"
#include "x3_record.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

using namespace tqllm;
static void check(cudaError_t rc) { if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }
static void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
template <class T> struct Device {
    T * p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    void put(const std::vector<T> & x) {
        check(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
        check(cudaStreamSynchronize(cudaStreamPerThread));  // the copy is on this stream, the kernels on others
    }
    std::vector<T> get(size_t n) { std::vector<T> x(n); check(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return x; }
};

int main() try {
    tqllm::skip_test_without_mma("x3_padded_bank");
    const auto * wf = expert_weight_format(GGML_X3);
    constexpr int layers = 2, experts = 12, cap = 5, hidden = 512, ff = 1024, topk = 3;
    const size_t up_b = x3_padded_slot_bytes(ff, hidden, 40), dn_b = x3_padded_slot_bytes(hidden, ff, 40);
    std::mt19937 rng(306);
    std::array<std::shared_ptr<std::vector<uint8_t>>, 2 * layers> lay;
    std::vector<std::vector<char>> slot(size_t(2 * layers * experts));  // [layer][up, down][expert]
    for (int l = 0; l < layers; ++l)
        for (int p = 0; p < 2; ++p) {
            auto & w = lay[size_t(2 * l + p)];
            w = std::make_shared<std::vector<uint8_t>>();
            const int rows = p ? hidden : ff, cols = p ? ff : hidden;
            for (int e = 0; e < experts; ++e) {
                w->push_back(uint8_t(2 + (p ? e * 3 + e / 4 + l + 1 : e + l) % 4));
                auto & d = slot[size_t((2 * l + p) * experts + e)];
                d.assign(p ? dn_b : up_b, 0);
                for (size_t i = 0; i + 2 <= d.size(); i += 2) {
                    const uint16_t v = uint16_t(rng());
                    std::memcpy(d.data() + i, &v, 2);
                }
                for (int i = 0; i < rows + cols; ++i) {
                    const uint16_t v = (rng() & 1u) ? 0x3400u : 0xb800u;
                    std::memcpy(d.data() + x3_slot_suh_offset() + size_t(i) * 2, &v, 2);
                }
                const X3Record rec = x3_record_make(uint32_t(rows), uint32_t(cols), uint32_t(8 * w->back()), X3_CODEC_MUL1);
                std::memcpy(d.data(), &rec, sizeof rec);
            }
        }
    auto bytes_of = [&](int l, int p, int e) -> const std::vector<char> & { return slot[size_t((2 * l + p) * experts + e)]; };
    MixedExpertCache::Source src = [&](int l, int e) -> std::array<ExpertPayload, 3> {
        const auto & u = bytes_of(l, 0, e), & d = bytes_of(l, 1, e);
        return {{{0, {nullptr, 0}}, {GGML_X3, {u.data(), u.size()}}, {GGML_X3, {d.data(), d.size()}}}};
    };
    auto name_layouts = [&](MixedExpertCache & c) {
        for (int l = 0; l < layers; ++l) for (int p = 0; p < 2; ++p) c.set_expert_layouts(l, 1 + p, lay[size_t(2 * l + p)]);
    };
    cudaStream_t st = nullptr, ms = nullptr;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
    {
        MixedExpertCache all(layers, experts, hidden, ff, experts, size_t(256) << 20, src, st);
        name_layouts(all);
        std::vector<int> every(experts);
        for (int e = 0; e < experts; ++e) every[size_t(e)] = e;
        constexpr int kN = 6;
        std::vector<__half> hx(size_t(kN) * hidden), ha(size_t(kN * topk) * ff);
        for (auto & v : hx) v = __float2half(float(int(rng() & 1023u) - 512) * 1e-3f);
        for (auto & v : ha) v = __float2half(float(int(rng() & 1023u) - 512) * 1e-3f);
        Device<__half> dx(hx.size()), da(ha.size());
        dx.put(hx); da.put(ha);
        Device<__nv_bfloat16> yu(size_t(kN * topk) * ff), yd(size_t(kN * topk) * hidden);
        // y of `ids` (n tokens) through the slots `sl` of one pair of matrices: decode / verify, then the grouped prompt path
        auto outputs = [&](const Mat & u, const Mat & d, const std::vector<int> & sl, int n) {
            const int A = n * topk, S = u.rows / ff;
            std::vector<uint16_t> out;
            auto take = [&](Device<__nv_bfloat16> & y, size_t el) {
                const auto h = y.get(el);
                const size_t at = out.size();
                out.resize(at + el);
                std::memcpy(out.data() + at, h.data(), el * 2);
            };
            Device<int> di{size_t(A)};
            di.put(sl);
            u.fmt->expert_matvec(u, dx.p, yu.p, ff, di.p, n, topk, false, st);
            d.fmt->expert_matvec(d, da.p, yd.p, hidden, di.p, n, topk, true, st);
            check(cudaStreamSynchronize(st));
            take(yu, size_t(A) * ff); take(yd, size_t(A) * hidden);
            std::vector<int> cnt(size_t(S), 0), grp(size_t(S) * size_t(A), 0);
            for (int a = 0; a < A; ++a) grp[size_t(sl[size_t(a)]) * size_t(A) + size_t(cnt[size_t(sl[size_t(a)])]++)] = a;
            Device<int> dg(grp.size());
            dg.put(grp);
            require(u.slot_layouts && d.slot_layouts, "padded bank matrices name their slots' layouts");
            require(u.fmt->expert_gemm_with_host_counts(u, dx.p, yu.p, ff, nullptr, cnt.data(), dg.p, A, S, topk, false, st) &&
                    d.fmt->expert_gemm_with_host_counts(d, da.p, yd.p, hidden, nullptr, cnt.data(), dg.p, A, S, topk, true, st),
                    "padded bank grouped GEMM");
            check(cudaStreamSynchronize(st));
            take(yu, size_t(A) * ff); take(yd, size_t(A) * hidden);
            wf->check_expert_slots();
            return out;
        };
        auto want = [&](int l, const std::vector<int> & ids, int n) {
            const auto sl = all.prepare_for_compute(l, every);
            std::vector<int> of(ids.size());
            for (size_t i = 0; i < ids.size(); ++i) of[i] = sl[size_t(ids[i])];
            return outputs(all.up(), all.down(), of, n);
        };
        auto pick = [&](int n) {  // n tokens x topk over at most `cap` distinct experts
            std::vector<int> pool = every, ids;
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int a = 0; a < n * topk; ++a) ids.push_back(pool[size_t(a % topk + (a / topk) % (cap - topk + 1))]);
            return ids;
        };
        auto churn = [&](MixedExpertCache & c, int steps, const char * why) {
            for (int i = 0; i < steps; ++i) {
                const int l = i % layers, n = 1 + i % kN;
                const auto ids = pick(n);
                const auto sl = c.prepare_for_compute(l, ids);
                require(outputs(c.up(), c.down(), sl, n) == want(l, ids, n), why);
            }
        };
        {
            MixedExpertCache c(layers, experts, hidden, ff, cap, size_t(256) << 20, src, st);
            name_layouts(c);
            c.set_layer_slots({cap, cap});
            c.set_layer_tiers({topk, topk}, size_t(64) << 20);
            c.set_miss_stream(ms);
            c.set_loader_miss_pipeline(true);
            churn(c, 24, "padded bank with evictions differs from the full bank");
            require(c.stats().evictions > 0, "the small bank evicted");
            c.release_bank(0);
            churn(c, 6, "padded bank after a release differs");
            c.clear();
            churn(c, 6, "padded bank after clear differs");
            // rebuilt smaller, then back: the slots are copied on the device
            require(c.shrink_to_free(4 * (up_b + dn_b), topk) == 2 && c.slots(0) < cap && c.slots(1) < cap, "the banks were rebuilt smaller");
            for (int l = 0; l < layers; ++l) {
                const auto ids = pick(1);
                const auto sl = c.prepare_for_compute(l, ids);
                require(outputs(c.up(), c.down(), sl, 1) == want(l, ids, 1), "padded bank after shrink differs");
            }
            require(c.regrow(0) > 0 && c.slots(0) == cap && c.slots(1) == cap, "the banks grew back");
            churn(c, 6, "padded bank after regrow differs");
            bool threw = false;
            try { c.set_expert_layouts(0, 1, lay[0]); } catch (const std::exception &) { threw = true; }
            require(threw, "expert layouts are fixed once the layer has a bank");
            c.set_miss_stream(nullptr);
        }
        {
            const size_t block = up_b + dn_b, tier_b = block * 14;
            char * mem = nullptr;
            check(cudaMallocHost(reinterpret_cast<void **>(&mem), tier_b));
            {
                HostExpertTier tier(layers, experts, {block, block}, mem, tier_b, [&](int l, int e, char * dst) {
                    std::memcpy(dst, bytes_of(l, 0, e).data(), up_b);
                    std::memcpy(dst + up_b, bytes_of(l, 1, e).data(), dn_b);
                }, 2);
                MixedExpertCache c(layers, experts, hidden, ff, cap, size_t(256) << 20, src, st);
                name_layouts(c);
                c.set_miss_stream(ms);
                c.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/true);
                churn(c, 40, "padded bank behind the host tier (copy-back) differs from the full bank");
                require(tier.stats().loads > 0, "the host tier served experts");
                // transient scratch: two groups in flight, each with its own experts and widths
                require(c.init_transient_scratch(6, block) > 0, "transient scratch");
                for (int i = 0; i < 6; ++i) {
                    const int l = i % layers, g = i & 1;
                    std::vector<int> ids = pick(1);
                    std::vector<const char *> ptrs;
                    std::vector<std::vector<char>> host;
                    for (int e : ids) {
                        host.push_back(bytes_of(l, 0, e));
                        host.back().insert(host.back().end(), bytes_of(l, 1, e).begin(), bytes_of(l, 1, e).end());
                    }
                    for (const auto & h : host) ptrs.push_back(h.data());
                    const auto tb = c.stage_transient_scratch(l, ids, ptrs, g);
                    c.wait_transient_scratch(g);
                    std::vector<int> sl;
                    for (int k = 0; k < topk; ++k) sl.push_back(tb.slot_base + k);
                    require(outputs(tb.up, tb.down, sl, 1) == want(l, ids, 1), "padded transient scratch differs from the full bank");
                    c.release_transient_scratch(g);
                }
                c.set_miss_stream(nullptr);
                c.set_host_tier(nullptr);
            }
            check(cudaFreeHost(mem));
        }
    }
    check(cudaStreamDestroy(ms));
    check(cudaStreamDestroy(st));
    std::puts("X3 padded expert bank (mixed widths: evictions, copy-back, rebuild, transient scratch, grouped prompt) PASS");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
