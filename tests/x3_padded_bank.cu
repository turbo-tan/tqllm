// A bank whose experts differ in trellis width, up and down independently (padded slots, x3_record.hpp): whatever moves an
// expert (evictions, host tier with copy-back, a bank rebuilt smaller and larger, transient scratch, clear), its slot runs
// with its own width. Every output equals a bank that holds all experts, bit for bit. Then the same with slots of their own
// size (sized_slots.hpp): the bank takes the bytes the plan counts, and every expert sits in a slot that holds it.
#include "device_caps.hpp"
#include "host_expert_tier.hpp"
#include "host_staging.hpp"
#include "packed_experts.hpp"
#include "quant_kernels.cuh"
#include "tq3_expert_cache.hpp"
#include "x3_record.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace tqllm;
static void check(cudaError_t rc) { if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }
static void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
struct DelayGate {
    std::atomic<bool> release{false};
    std::atomic<bool> done{false};
};
static void delay_gate_cb(void * p) {
    auto * g = static_cast<DelayGate *>(p);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!g->release.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    g->done.store(true, std::memory_order_release);
}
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

// kh: the four trellis widths (words / 8) the experts take in turn, narrowest first.
static void padded_bank(const std::array<uint8_t, 4> & kh) {
    const auto * wf = expert_weight_format(GGML_X3);
    constexpr int layers = 2, experts = 12, cap = 5, hidden = 512, ff = 1024, topk = 3;
    const size_t up_b = x3_padded_slot_bytes(ff, hidden, 8u * kh[3]), dn_b = x3_padded_slot_bytes(hidden, ff, 8u * kh[3]);
    std::mt19937 rng(306);
    std::array<std::shared_ptr<std::vector<uint8_t>>, 2 * layers> lay;
    std::vector<std::vector<char>> slot(size_t(2 * layers * experts));  // [layer][up, down][expert]
    for (int l = 0; l < layers; ++l)
        for (int p = 0; p < 2; ++p) {
            auto & w = lay[size_t(2 * l + p)];
            w = std::make_shared<std::vector<uint8_t>>();
            const int rows = p ? hidden : ff, cols = p ? ff : hidden;
            for (int e = 0; e < experts; ++e) {
                w->push_back(kh[(p ? e * 3 + e / 4 + l + 1 : e + l) % 4]);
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
    for (int e = 0; e < experts; ++e) {  // a packed host copy (an engine that keeps every expert in RAM) holds the slots as they are
        const auto & u = bytes_of(0, 0, e), & d = bytes_of(0, 1, e);
        const std::array<ExpertPayload, 3> pay{{{GGML_X3, {u.data(), u.size()}}, {GGML_X3, {u.data(), u.size()}}, {GGML_X3, {d.data(), d.size()}}}};
        const auto parts = repack_expert(pay, hidden, ff, false);
        require(parts[0] == u && parts[2] == u && parts[4] == d && parts[1].empty() && parts[3].empty() && parts[5].empty(), "packed copy differs from the slot");
        require(expert_device_formats(pay, hidden, ff)[2] == wf, "packed copy: format of the device slot");
    }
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
            {   // Also exercise expert_matvec_dedup on padded & sized-slot banks (must match expert_matvec bit-for-bit).
                constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
                std::vector<int> h_gu, h_dn;
                int ng = 0;
                std::vector<int> open_at(size_t(S), -1);
                for (int a = 0; a < A; ++a) {
                    const int s_id = sl[size_t(a)];
                    int & at = open_at[size_t(s_id)];
                    if (at < 0 || h_gu[size_t(at) * DS + 1] == DC) {
                        at = ng++;
                        h_gu.resize(size_t(ng) * DS, 0);
                        h_dn.resize(size_t(ng) * DS, 0);
                        h_gu[size_t(at) * DS] = s_id;
                        h_dn[size_t(at) * DS] = s_id;
                    }
                    const int c = h_gu[size_t(at) * DS + 1]++;
                    h_dn[size_t(at) * DS + 1] = c + 1;
                    h_gu[size_t(at) * DS + 2 + c] = a / topk;
                    h_gu[size_t(at) * DS + 2 + DC + c] = a;
                    h_dn[size_t(at) * DS + 2 + c] = a;
                    h_dn[size_t(at) * DS + 2 + DC + c] = a;
                }
                Device<int> dgu(h_gu.size()), ddn(h_dn.size());
                dgu.put(h_gu); ddn.put(h_dn);
                check(cudaMemsetAsync(yu.p, 0xA5, size_t(A) * ff * 2, st));
                check(cudaMemsetAsync(yd.p, 0xA5, size_t(A) * hidden * 2, st));
                u.fmt->expert_matvec_dedup(u, dx.p, yu.p, ff, dgu.p, ng, st);
                d.fmt->expert_matvec_dedup(d, da.p, yd.p, hidden, ddn.p, ng, st);
                check(cudaStreamSynchronize(st));
                const size_t base_u = out.size() - size_t(A) * (ff + hidden);
                const auto du_h = yu.get(size_t(A) * ff), dd_h = yd.get(size_t(A) * hidden);
                require(std::memcmp(du_h.data(), out.data() + base_u, size_t(A) * ff * 2) == 0 &&
                        std::memcmp(dd_h.data(), out.data() + base_u + size_t(A) * ff, size_t(A) * hidden * 2) == 0,
                        "padded bank expert_matvec_dedup differs from expert_matvec");
            }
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
        // ---- slots of their own size
        std::array<std::shared_ptr<const SizedSlots>, layers> own;
        for (int l = 0; l < layers; ++l) {
            std::vector<SizedSlots::Size> v;
            for (int e = 0; e < experts; ++e)
                v.push_back({0, uint32_t(x3_padded_slot_bytes(ff, hidden, (*lay[size_t(2 * l)])[size_t(e)] * 8u)),
                             uint32_t(x3_padded_slot_bytes(hidden, ff, (*lay[size_t(2 * l + 1)])[size_t(e)] * 8u))});
            own[size_t(l)] = std::make_shared<const SizedSlots>(std::move(v), topk);
        }
        auto size_slots = [&](MixedExpertCache & c) {
            name_layouts(c);
            for (int l = 0; l < layers; ++l) c.set_sized_slots(l, own[size_t(l)]);
        };
        auto sound = [&](MixedExpertCache & c, const char * why) {
            for (int l = 0; l < layers; ++l) {
                if (!c.bank_ready(l)) continue;
                require(c.bank_bytes(l) == own[size_t(l)]->bytes(c.slots(l)), why);
                const auto st_l = c.bank_state(l);
                const auto t = own[size_t(l)]->table(c.slots(l));
                for (size_t j = 0; j < st_l.ids.size(); ++j)
                    require(st_l.ids[j] < 0 || SizedSlots::fits(t[j], own[size_t(l)]->of(st_l.ids[j])), "an expert sits in a slot that holds it");
            }
        };
        // every resident expert computes what the full bank computes
        auto contents = [&](MixedExpertCache & c, int l, const char * why) {
            const auto held = c.resident_experts(l);
            const uint64_t missed = c.stats().misses;
            require(int(held.size()) >= topk, "the bank kept experts");
            for (size_t i = 0; i < held.size(); ++i) {
                std::vector<int> ids;
                for (size_t k = 0; k < size_t(topk); ++k) ids.push_back(held[(i + k) % held.size()]);
                const auto sl = c.prepare_for_compute(l, ids);
                require(outputs(c.up(), c.down(), sl, 1) == want(l, ids, 1), why);
            }
            require(c.stats().misses == missed, "the residents were read from the bank");
        };
        int refused = 0, crowded = 0;
        auto churn_sized = [&](MixedExpertCache & c, int steps, const char * why) {
            for (int i = 0; i < steps; ++i) {
                const int l = i % layers, n = 1 + i % kN;
                const auto ids = pick(n);
                std::vector<int> uniq;
                for (int e : ids) if (std::find(uniq.begin(), uniq.end(), e) == uniq.end()) uniq.push_back(e);
                const size_t fit = c.fit_prefix(l, uniq, 0, uniq.size());
                require(fit >= std::min(uniq.size(), size_t(topk)), "top-k experts always fit");
                if (fit < uniq.size()) {  // refused before anything is touched
                    const auto before = c.bank_ready(l) ? c.bank_state(l).ids : std::vector<int>{};
                    bool threw = false;
                    try { (void) c.prepare(l, ids); } catch (const std::invalid_argument &) { threw = true; }
                    require(threw, "a set that fit_prefix splits is refused");
                    require(!c.bank_ready(l) || before.empty() || c.bank_state(l).ids == before, "a refused set leaves the bank as it was");
                    ++refused;
                    continue;
                }
                crowded += uniq.size() > size_t(topk);
                const auto sl = c.prepare_for_compute(l, ids);
                require(outputs(c.up(), c.down(), sl, n) == want(l, ids, n), why);
                sound(c, "the bank takes the bytes the size table has");
            }
        };
        {
            MixedExpertCache c(layers, experts, hidden, ff, experts, size_t(256) << 20, src, st);
            size_slots(c);
            for (int l = 0; l < layers; ++l) (void) c.prepare_for_compute(l, every);
            size_t exact = 0;
            for (int e = 0; e < experts; ++e) exact += SizedSlots::total(own[0]->of(e));
            require(c.bank_bytes(0) == exact && exact < size_t(experts) * (up_b + dn_b), "a full bank takes what its experts take");
            sound(c, "full bank");
            std::vector<int> slot_of;
            require(c.full_bank(0, slot_of), "the full bank holds every expert");
            for (int l = 0; l < layers; ++l) contents(c, l, "full bank of own-size slots differs");
            // from full to partial and back: the slots are copied on the device
            c.set_layer_tiers({topk, topk}, size_t(64) << 20);
            for (size_t need : {size_t(1), 4 * (up_b + dn_b), exact}) {
                const size_t before = c.bank_bytes(0) + c.bank_bytes(1);
                require(c.shrink_to_free(need, topk) > 0, "own-size banks were rebuilt smaller");
                const size_t after = c.bank_bytes(0) + c.bank_bytes(1);
                require(after + need <= before || (c.slots(0) == topk && c.slots(1) == topk), "the shrink freed what was asked");
                sound(c, "after a shrink");
                for (int l = 0; l < layers; ++l) contents(c, l, "own-size bank after shrink differs");
            }
            require(c.regrow(0) == layers && c.slots(0) == experts, "the own-size banks grew back");
            sound(c, "after a regrow");
            for (int l = 0; l < layers; ++l) {
                contents(c, l, "own-size bank after regrow differs");
                (void) c.prepare_for_compute(l, every);  // an expert's exact slot is still free for it
                contents(c, l, "own-size bank refilled to full differs");
            }
            require(c.full_bank(0, slot_of) && c.full_bank(1, slot_of), "full again");
        }
        for (int slots = topk; slots < experts; slots += 2) {
            MixedExpertCache c(layers, experts, hidden, ff, slots, size_t(256) << 20, src, st);
            size_slots(c);
            c.set_layer_slots({slots, slots});
            c.set_layer_tiers({topk, topk}, size_t(64) << 20);
            c.set_miss_stream(ms);
            c.set_loader_miss_pipeline(true);
            c.set_adaptive_heat((slots & 2) != 0);
            if (slots >= cap) {
                churn_sized(c, 24, "own-size bank with evictions differs from the full bank");
                require(c.stats().evictions > 0, "the own-size bank evicted");
                c.release_bank(0);
                churn_sized(c, 6, "own-size bank after a release differs");
                // guesses go to empty slots that hold them, never over another expert
                c.set_loader_drip(true);
                c.clear();
                (void) c.prepare_for_compute(0, {0, 1, 2});
                const auto evicted = c.stats().evictions;
                c.queue_refill(0, every);
                while (c.refill_queued()) (void) c.drip_refill(size_t(1) << 30);
                require(c.stats().evictions == evicted && c.resident(0, 0) && c.resident(0, 1) && c.resident(0, 2), "a refill evicts nothing");
                sound(c, "after a refill");
                contents(c, 0, "own-size bank after a refill differs");
                churn_sized(c, 6, "own-size bank after clear differs");
                const int grown = slots;
                if (slots > topk) {
                    require(c.shrink_to_free(2 * (up_b + dn_b), topk) > 0, "the partial banks were rebuilt smaller");
                    for (int l = 0; l < layers; ++l) if (c.bank_ready(l)) contents(c, l, "partial own-size bank after shrink differs");
                    require(c.regrow(0) > 0 && c.slots(0) == grown && c.slots(1) == grown, "the partial banks grew back");
                    for (int l = 0; l < layers; ++l) contents(c, l, "partial own-size bank after regrow differs");
                }
                (void) c.grow_into(0, std::min(experts, slots + 2));
                sound(c, "after grow_into");
                for (int l = 0; l < layers; ++l) contents(c, l, "own-size bank after grow_into differs");
            } else {  // exactly top-k slots: any top-k experts run
                for (int i = 0; i < 24; ++i) {
                    const auto ids = pick(1);
                    const auto sl = c.prepare_for_compute(i % layers, ids);
                    require(outputs(c.up(), c.down(), sl, 1) == want(i % layers, ids, 1), "a bank of top-k own-size slots differs");
                    sound(c, "top-k slots");
                }
            }
            c.set_miss_stream(nullptr);
        }
        for (const bool exclusive : {false, true}) {  // host tier: its blocks keep the widest size
            const size_t block = up_b + dn_b, tier_b = block * 14;
            char * mem = nullptr;
            check(cudaMallocHost(reinterpret_cast<void **>(&mem), tier_b));
            {
                HostExpertTier tier(layers, experts, {block, block}, mem, tier_b, [&](int l, int e, char * dst) {
                    std::memcpy(dst, bytes_of(l, 0, e).data(), up_b);
                    std::memcpy(dst + up_b, bytes_of(l, 1, e).data(), dn_b);
                }, 2);
                MixedExpertCache c(layers, experts, hidden, ff, cap, size_t(256) << 20, src, st);
                size_slots(c);
                c.set_adaptive_heat(true);
                c.set_miss_stream(ms);
                c.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/false, /*decode_exclusive=*/exclusive);
                churn_sized(c, 40, "own-size bank behind the host tier (copy-back) differs from the full bank");
                require(tier.stats().loads > 0 && c.stats().demote_copies > 0, "the host tier served experts and took them back");
                int promoted = 0;
                for (int i = 0; i < 24; ++i) {
                    const int l = i % layers;
                    std::vector<MixedExpertCache::AsyncPromoteItem> items;
                    for (int e = 0; e < experts; ++e)
                        if (!c.resident(l, e) && tier.peek(l, e) >= 0) items.push_back({l, e, false});
                    promoted += c.promote_async_batch(items, 2 * block);
                    c.wait_misses();
                    contents(c, l, "own-size bank after background promotions differs");
                    sound(c, "after promotions");
                    churn_sized(c, 2, "own-size bank between promotions differs");
                }
                // every card has the background lane, the GB10 too: with a host tier its copies take the same path
                require(promoted > 0, "background promotions ran");
                require(c.init_transient_scratch(6, block) > 0, "transient scratch");
                for (int i = 0; i < 6; ++i) {
                    const int l = i % layers, g = i & 1;
                    const std::vector<int> ids = pick(1);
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
                    require(outputs(tb.up, tb.down, sl, 1) == want(l, ids, 1), "transient scratch beside an own-size bank differs");
                    c.release_transient_scratch(g);
                }
                c.set_miss_stream(nullptr);
                c.set_host_tier(nullptr);
            }
            check(cudaFreeHost(mem));
        }
        require(refused > 0 && crowded > 0, "sets above top-k were both placed and refused");
        {  // a size table that differs from what the experts store never becomes a bank
            auto v = std::vector<SizedSlots::Size>(size_t(experts), own[0]->widest());
            MixedExpertCache c(layers, experts, hidden, ff, cap, size_t(256) << 20, src, st);
            name_layouts(c);
            c.set_sized_slots(0, std::make_shared<const SizedSlots>(v, topk));
            bool threw = false;
            try { (void) c.prepare(0, {0, 1, 2}); } catch (const std::invalid_argument &) { threw = true; }
            require(threw, "sizes must match the experts' layouts");
        }
        {   // Mixed compact (layer 0, per-expert SizedSlots) + non-compact (layer 1, widest-stride SizedSlots)
            // HostExpertTier & stage_transient_scratch regression (#633):
            // layer 0 packs [up(e)|down(e)] back-to-back while layer 1 keeps [up(e) @ 0 | down(e) @ up_b].
            const size_t block = up_b + dn_b;
            const size_t chunk_b = size_t(experts) * block;
            char * m0 = nullptr;
            char * m1 = nullptr;
            check(cudaMallocHost(&m0, chunk_b));
            check(cudaMallocHost(&m1, chunk_b));
            auto compact_bytes_of = [&](int l, int e) {
                const auto & sz = own[size_t(l)]->of(e);
                std::vector<char> buf(size_t(sz[1]) + size_t(sz[2]), 0);
                std::memcpy(buf.data(), bytes_of(l, 0, e).data(), size_t(sz[1]));
                std::memcpy(buf.data() + size_t(sz[1]), bytes_of(l, 1, e).data(), size_t(sz[2]));
                return buf;
            };
            const std::vector<std::shared_ptr<const SizedSlots>> ht_sized = {own[0], nullptr};
            HostExpertTier tier(layers, experts, {block, block}, nullptr, 0,
                                [&](int l, int e, char * dst) {
                                    if (l == 0) {
                                        const auto buf = compact_bytes_of(0, e);
                                        std::memcpy(dst, buf.data(), buf.size());
                                    } else {
                                        std::memcpy(dst, bytes_of(1, 0, e).data(), up_b);
                                        std::memcpy(dst + up_b, bytes_of(1, 1, e).data(), dn_b);
                                    }
                                },
                                2, chunk_b, 2, experts, {}, 1.0, 2, ht_sized);
            tier.attach(0, m0);
            tier.attach(1, m1);
            require(tier.has_expert_classes() && tier.layer_has_compact_blocks(0) && !tier.layer_has_compact_blocks(1),
                    "mixed compact + non-compact HostExpertTier reports per-layer compact state");

            MixedExpertCache c(layers, experts, hidden, ff, cap, size_t(256) << 20, src, st);
            size_slots(c);
            c.set_miss_stream(ms);
            // Global set_compact_host_blocks(true) must still respect tier->layer_has_compact_blocks(layer) per layer.
            c.set_compact_host_blocks(true);
            c.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/false);
            for (int l = 0; l < layers; ++l) {
                std::vector<int> all_e;
                for (int e = 0; e < experts; ++e) all_e.push_back(e);
                tier.ensure(l, all_e, [] {});
                tier.unpin_all();
                tier.complete(tier.mark() + 1);
            }
            for (int l = 0; l < layers; ++l) {
                const std::vector<int> ids = {0, 1, 2, 3, 4, 5};
                for (size_t off = 0; off < ids.size(); off += size_t(topk)) {
                    const std::vector<int> sub(ids.begin() + ptrdiff_t(off), ids.begin() + ptrdiff_t(off + topk));
                    const auto sl = c.prepare(l, sub);
                    c.wait_misses();
                    require(outputs(c.up(), c.down(), sl, 1) == want(l, sub, 1),
                            "mixed compact/non-compact prepare() H2D must match reference bitwise");
                }
            }
            // Tier-backed stage_transient_scratch() on both layer 0 (compact==true) and layer 1 (compact==false).
            require(c.init_transient_scratch(6, block) > 0, "mixed compact transient scratch");
            for (int l = 0; l < layers; ++l) {
                const std::vector<int> ids = {1, 4, 7};
                std::vector<const char *> ptrs;
                for (int e : ids) ptrs.push_back(tier.peek_ptr(l, e));
                const int g = l & 1;
                const auto tb = c.stage_transient_scratch(l, ids, ptrs, g);
                c.wait_transient_scratch(g);
                std::vector<int> sl;
                for (int k = 0; k < topk; ++k) sl.push_back(tb.slot_base + k);
                require(outputs(tb.up, tb.down, sl, 1) == want(l, ids, 1),
                        "mixed compact/non-compact stage_transient_scratch() must match reference bitwise");
                c.release_transient_scratch(g);
            }
            // Standalone stage_transient_scratch() with explicit per-layer compact flags (no HostExpertTier).
            c.set_host_tier(nullptr);
            c.set_compact_host_blocks(0, true);
            c.set_compact_host_blocks(1, false);
            for (int l = 0; l < layers; ++l) {
                const std::vector<int> ids = {2, 5, 9};
                std::vector<std::vector<char>> host;
                std::vector<const char *> ptrs;
                for (int e : ids) {
                    if (l == 0) {
                        host.push_back(compact_bytes_of(0, e));
                    } else {
                        host.push_back(bytes_of(1, 0, e));
                        host.back().insert(host.back().end(), bytes_of(1, 1, e).begin(), bytes_of(1, 1, e).end());
                    }
                    ptrs.push_back(host.back().data());
                }
                const int g = l & 1;
                const auto tb = c.stage_transient_scratch(l, ids, ptrs, g);
                c.wait_transient_scratch(g);
                std::vector<int> sl;
                for (int k = 0; k < topk; ++k) sl.push_back(tb.slot_base + k);
                require(outputs(tb.up, tb.down, sl, 1) == want(l, ids, 1),
                        "standalone per-layer compact stage_transient_scratch() must match reference bitwise");
                c.release_transient_scratch(g);
            }
            c.set_miss_stream(nullptr);
            check(cudaFreeHost(m1));
            check(cudaFreeHost(m0));

            // Whole-bank demote_bank() (release_bank) regression for mixed compact (layer 0) + non-compact (layer 1):
            // tight single-chunk tier leaves zero slack past the smallest compact class at the chunk tail so
            // widest-stride plane offsets in demote_bank() would both corrupt blocks and overrun cudaMallocHost.
            {
                const size_t tight_b = own[0]->bytes(experts) + size_t(experts) * block;
                PinnedArray<char> m_tight;
                m_tight.reserve(tight_b, "tight host tier");
                std::memset(m_tight.data(), 0xA5, tight_b);

                HostExpertTier tight_tier(layers, experts, {block, block}, nullptr, 0,
                                          [](int, int, char *) {
                                              throw std::runtime_error("unexpected disk reload after demote_bank");
                                          },
                                          2, tight_b, 1, experts, {}, 1.0, 1, ht_sized);
                tight_tier.attach(0, m_tight.data());
                require(tight_tier.blocks() == 2 * experts,
                        "tight mixed tier packs every expert of both layers with zero trailing slack");

                MixedExpertCache cd(layers, experts, hidden, ff, experts, size_t(256) << 20, src, st);
                size_slots(cd);
                cd.set_miss_stream(ms);
                for (int l = 0; l < layers; ++l) {
                    (void) cd.prepare(l, every);
                    cd.wait_misses();
                }
                cd.set_compact_host_blocks(true);
                cd.set_host_tier(&tight_tier, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/false);

                const uint64_t dem0 = tight_tier.stats().demotes;
                cd.release_bank(0);
                require(tight_tier.stats().demotes == dem0 + uint64_t(experts),
                        "release_bank(0) demoted every compact layer-0 expert");
                const uint64_t dem1 = tight_tier.stats().demotes;
                cd.release_bank(1);
                require(tight_tier.stats().demotes == dem1 + uint64_t(experts),
                        "release_bank(1) demoted every non-compact layer-1 expert");

                for (int e = 0; e < experts; ++e) {
                    const char * p0 = tight_tier.peek_ptr(0, e);
                    const auto ref0 = compact_bytes_of(0, e);
                    require(p0 != nullptr && std::memcmp(p0, ref0.data(), ref0.size()) == 0,
                            "demote_bank compact layer-0 host block must match bitwise without neighbor clobber");
                    const char * p1 = tight_tier.peek_ptr(1, e);
                    const auto & sz1 = own[1]->of(e);
                    require(p1 != nullptr &&
                                std::memcmp(p1, bytes_of(1, 0, e).data(), size_t(sz1[1])) == 0 &&
                                std::memcmp(p1 + up_b, bytes_of(1, 1, e).data(), size_t(sz1[2])) == 0,
                            "demote_bank non-compact layer-1 host block must match bitwise");
                    if (size_t(sz1[1]) < up_b) {
                        require(p1[size_t(sz1[1])] == char(0xA5),
                                "demote_bank non-compact layer-1 preserves widest-stride gap between planes");
                    }
                }

                // Re-prepare from the demoted HostExpertTier blocks (throwing loader forbids disk reload).
                for (int l = 0; l < layers; ++l) {
                    for (const std::vector<int> sub : {std::vector<int>{0, 1, 4}, std::vector<int>{5, 8, 9}}) {
                        const auto sl = cd.prepare(l, sub);
                        cd.wait_misses();
                        require(outputs(cd.up(), cd.down(), sl, 1) == want(l, sub, 1),
                                "re-prepare from demote_bank host blocks must match reference bitwise");
                    }
                }
                cd.set_miss_stream(nullptr);
                cd.set_host_tier(nullptr);
            }

            // Compact prepacked prefetch() / pump() regression: exact-sized per-expert pinned allocations have zero
            // slack past compact bytes, so reading widest expert_bytes() would overrun host memory.
            {
                std::vector<PinnedArray<char>> pinned(static_cast<size_t>(experts));
                for (int e = 0; e < experts; ++e) {
                    const auto buf = compact_bytes_of(0, e);
                    pinned[size_t(e)].reserve(buf.size(), "compact prepacked block");
                    std::memcpy(pinned[size_t(e)].data(), buf.data(), buf.size());
                }
                {
                    MixedExpertCache cp(layers, experts, hidden, ff, cap, size_t(256) << 20, src, st);
                    size_slots(cp);
                    cp.set_compact_host_blocks(0, true);
                    cp.set_prepacked(
                        [&](int l, int e) -> const char * { return l == 0 ? pinned[size_t(e)].data() : nullptr; },
                        /*registered=*/true);
                    cp.set_miss_stream(ms);
                    const auto sl0 = cp.prepare_for_compute(0, {0, 1, 4});
                    require(outputs(cp.up(), cp.down(), sl0, 1) == want(0, {0, 1, 4}, 1),
                            "compact prepacked initial prepare must match reference bitwise");
                    const std::vector<int> pf_ids = {5, 8, 11};
                    size_t want_pf_b = 0;
                    for (int e : pf_ids) want_pf_b += SizedSlots::total(own[0]->of(e));
                    require(want_pf_b < pf_ids.size() * block,
                            "prefetched compact experts must be strictly narrower than widest stride");
                    cp.set_guess_link_depth(3);
                    cp.prefetch(0, pf_ids, ms);
                    require(cp.stats().pf_copy_bytes == want_pf_b,
                            "compact prepacked prefetch must copy exact compact bytes");
                    const auto sl1 = cp.prepare_for_compute(0, pf_ids);
                    require(cp.prefetch_used() == pf_ids.size(),
                            "compact prepacked prepare must consume all prefetched experts");
                    require(outputs(cp.up(), cp.down(), sl1, 1) == want(0, pf_ids, 1),
                            "compact prepacked prefetch/pump must match reference bitwise");
                    cp.set_miss_stream(nullptr);
                }
                check(cudaDeviceSynchronize());
            }

            // Mixed variable-width up (named layout) + uniform down (unnamed layout) compact validate_prepacked()
            // regression: plane 2 validation must look at compact offset held_bytes(1, e), not widest up_b.
            {
                const auto & uniform_dn = bytes_of(0, 1, 7);  // the widest -> valid dn_b padded slot
                std::vector<SizedSlots::Size> v_mix(static_cast<size_t>(experts));
                std::vector<PinnedArray<char>> pinned(static_cast<size_t>(experts));
                for (int e = 0; e < experts; ++e) {
                    const uint32_t u_b = own[0]->of(e)[1];
                    v_mix[size_t(e)] = {0u, u_b, uint32_t(dn_b)};
                    pinned[size_t(e)].reserve(size_t(u_b) + dn_b, "compact mixed/uniform block");
                    std::memcpy(pinned[size_t(e)].data(), bytes_of(0, 0, e).data(), size_t(u_b));
                    std::memcpy(pinned[size_t(e)].data() + size_t(u_b), uniform_dn.data(), dn_b);
                }
                auto mix_sized = std::make_shared<const SizedSlots>(v_mix, topk);
                MixedExpertCache::Source mix_src = [&](int l, int e) -> std::array<ExpertPayload, 3> {
                    const auto & u = bytes_of(l, 0, e);
                    return {{{0, {nullptr, 0}}, {GGML_X3, {u.data(), u.size()}}, {GGML_X3, {uniform_dn.data(), dn_b}}}};
                };
                {
                    MixedExpertCache cv(1, experts, hidden, ff, cap, size_t(256) << 20, mix_src, st);
                    cv.set_expert_layouts(0, 1, lay[0]);  // only projection 1 named; projection 2 uniform & unnamed
                    cv.set_sized_slots(0, mix_sized);
                    cv.set_compact_host_blocks(0, true);
                    cv.set_prepacked(
                        [&](int l, int e) -> const char * { return l == 0 ? pinned[size_t(e)].data() : nullptr; },
                        /*registered=*/true);
                    cv.set_miss_stream(ms);
                    (void) cv.prepare_for_compute(0, {0, 1, 4});
                    cv.prefetch(0, {5, 8, 11}, ms);
                    (void) cv.prepare_for_compute(0, {5, 8, 11});
                    // Corrupt an uncached narrow expert's uniform down header at compact offset held_bytes(1, 9) to confirm validation runs there.
                    require(size_t(v_mix[9][1]) < up_b, "expert 9 up projection must be strictly narrower than up_b");
                    std::memset(pinned[9].data() + size_t(v_mix[9][1]), 0, sizeof(X3Record));
                    bool threw = false;
                    try { (void) cv.prepare_for_compute(0, {9, 2, 3}); } catch (const std::invalid_argument &) { threw = true; }
                    require(threw, "validate_prepacked must inspect uniform down slot at compact offset held_bytes(1, e)");
                    cv.set_miss_stream(nullptr);
                }
                check(cudaDeviceSynchronize());

                // Delayed async D2H copy-back regression: evicting narrow expert 9 into a poisoned compact
                // HostExpertTier with a gated miss stream must defer promote_async() without blocking and
                // synchronize in prepare_for_compute() before CPU validate_prepacked() inspects down's header.
                {
                    DelayGate gate{};
                    const size_t async_b = mix_sized->bytes(experts);
                    PinnedArray<char> m_async;
                    m_async.reserve(async_b, "async compact tier");
                    std::memset(m_async.data(), 0xA5, async_b);
                    const std::vector<std::shared_ptr<const SizedSlots>> ht_mix = {mix_sized};
                    HostExpertTier async_tier(
                        1, experts, {block}, nullptr, 0,
                        [&](int, int e, char * dst) {
                            require(e != 9 && e != 1 && e != 4,
                                    "unexpected disk reload for demoted narrow compact expert");
                            const size_t u_b = size_t(v_mix[size_t(e)][1]);
                            std::memcpy(dst, bytes_of(0, 0, e).data(), u_b);
                            std::memcpy(dst + u_b, uniform_dn.data(), dn_b);
                        },
                        1, async_b, 1, experts, {}, 1.0, 1, ht_mix);
                    async_tier.attach(0, m_async.data());

                    MixedExpertCache cv_async(1, experts, hidden, ff, topk, size_t(256) << 20, mix_src, st);
                    cv_async.set_expert_layouts(0, 1, lay[0]);
                    cv_async.set_sized_slots(0, mix_sized);
                    cudaStream_t up = cv_async.set_miss_stream(ms);
                    struct GateGuard {
                        DelayGate & g;
                        cudaStream_t s;
                        std::thread t;
                        ~GateGuard() {
                            g.release.store(true, std::memory_order_release);
                            if (t.joinable()) t.join();
                            if (s) (void) cudaStreamSynchronize(s);
                        }
                    } guard{gate, up, {}};

                    (void) cv_async.prepare_for_compute(0, {9, 1, 4});
                    check(cudaStreamSynchronize(st));
                    check(cudaStreamSynchronize(up));
                    cv_async.set_compact_host_blocks(0, true);
                    cv_async.set_host_tier(&async_tier, /*prefetch=*/false, /*copy_back=*/true, /*scan_bypass=*/false);

                    // Hold up's queue behind delay_gate_cb so the eviction's D2H copy-back stays in flight
                    // while async_tier already publishes expert 9's 0xA5-poisoned block.
                    check(cudaLaunchHostFunc(up, delay_gate_cb, &gate));
                    (void) cv_async.prepare(0, {5, 8, 11});
                    require(async_tier.peek_ptr(0, 9) != nullptr,
                            "evicted narrow expert 9 must be published in async compact tier");
                    require(!gate.done.load(std::memory_order_acquire),
                            "D2H copy-back must remain queued behind delay gate");

                    // Non-blocking speculative promotion must defer rather than spin or read poisoned bytes.
                    require(cv_async.promote_async(0, {9}, false) == 0,
                            "promote_async must defer while D2H copy-back is still in flight");
                    require(!gate.done.load(std::memory_order_acquire),
                            "promote_async must not block waiting for D2H copy-back");

                    // Release the gate asynchronously and immediately re-prepare {9, 1, 4}: prepare must wait
                    // for the D2H copy-back before validate_prepacked() inspects expert 9's uniform down header.
                    guard.t = std::thread([&] {
                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                        gate.release.store(true, std::memory_order_release);
                    });
                    (void) cv_async.prepare_for_compute(0, {9, 1, 4});
                    require(gate.done.load(std::memory_order_acquire),
                            "prepare_for_compute must wait for in-flight D2H before CPU validation");
                    check(cudaStreamSynchronize(st));
                    check(cudaStreamSynchronize(up));
                    // Once D2H has landed, speculative promotion succeeds normally.
                    require(cv_async.promote_async(0, {5}, false) == 1,
                            "promote_async must succeed once D2H copy-back has landed");
                    cv_async.set_miss_stream(nullptr);
                    cv_async.set_host_tier(nullptr);
                }
                check(cudaDeviceSynchronize());
            }
        }
        std::printf("own-size slots: %d sets above top-k placed, %d refused\n", crowded, refused);
    }
    {   // Coalesced mixed-width prompt across all Mul1MixCodec widths KH={2..8} + non-mixable KH=10:
        // 1) Wide subcase: two mixable widths with cnt > 80 (KH=4: 85, KH=7: 90) so wide128 coalesces
        //    and executes case 56 (KH=7) in Mul1MixCodec, alongside wide64 (KH={2,3,5,6,8}) and KH=10,
        //    at kparts=1 (FUSED_OUT=1) and kparts=2 (FUSED_OUT=0).
        // 2) Narrow16 subcase: 9 (> kMaxWideParts = 8) narrow experts (cnt <= 16) per codec across all
        //    7 mixable widths KH={2..8} + KH=10 so xw_pmoe_promote_narrow_tails() returns false on any
        //    SM count and coalesced narrow16 launches actually execute x3_mul1_mix_pmoe for KH=2..8.
        std::uniform_real_distribution<float> rnd(-1.0f, 1.0f);
        auto run_mixed_case = [&](const std::vector<int> & khs, const std::vector<int> & cnts, int cap,
                                  const char * label) {
            const int n_exp = int(khs.size());
            std::vector<void *> ref_allocs;
            auto up_fn = [&](const void * src, size_t nbytes) -> const void * {
                void * dst = nullptr;
                check(cudaMalloc(&dst, nbytes));
                check(cudaMemcpy(dst, src, nbytes, cudaMemcpyHostToDevice));
                ref_allocs.push_back(dst);
                return dst;
            };
            for (const auto & dims : {std::array<int, 2>{512, 1024}, std::array<int, 2>{384, 3072}}) {
                const int rows = dims[0], cols = dims[1];
                const size_t slot_b = x3_padded_slot_bytes(rows, cols, 80);
                std::vector<char> recs, slots(static_cast<size_t>(n_exp) * slot_b, char(0x5a));
                std::vector<uint8_t> layouts(static_cast<size_t>(n_exp));
                for (int e = 0; e < n_exp; ++e) {
                    const X3Record rec =
                        x3_record_make(uint32_t(rows), uint32_t(cols), uint32_t(8 * khs[size_t(e)]), X3_CODEC_MUL1);
                    std::vector<uint16_t> tr(x3_trellis_bytes(rows, cols, rec.words) / 2);
                    for (auto & w : tr) w = uint16_t(rng() >> 16);
                    std::vector<__half> sc(size_t(rows) + size_t(cols));
                    for (auto & h : sc) h = __float2half(0.5f + std::fabs(rnd(rng)));
                    auto put = [&](const void * p, size_t n) {
                        recs.insert(recs.end(), static_cast<const char *>(p), static_cast<const char *>(p) + n);
                    };
                    put(&rec, sizeof rec); put(tr.data(), tr.size() * 2); put(sc.data(), sc.size() * 2);
                    char * sl = slots.data() + size_t(e) * slot_b;
                    std::memcpy(sl, &rec, sizeof rec);
                    std::memcpy(sl + x3_slot_trellis_offset(rows, cols), tr.data(), tr.size() * 2);
                    std::memcpy(sl + x3_slot_suh_offset(), sc.data(), sc.size() * 2);
                    layouts[size_t(e)] = uint8_t(khs[size_t(e)]);
                }
                wf->warm_expert_bank(rows, cols, slot_b);
                const Mat ref = wf->load(recs, rows * n_exp, cols, up_fn, st);
                Device<char> d_slots(slots.size());
                d_slots.put(slots);
                Mat bank{d_slots.p, GGML_X3, rows * n_exp, cols, nullptr, wf, nullptr, uint32_t(slot_b)};
                bank.slot_layouts = layouts.data();
                int total = 0;
                std::vector<int> cs(static_cast<size_t>(n_exp));
                std::vector<int> gs(static_cast<size_t>(n_exp) * static_cast<size_t>(cap), -1);
                for (int e = 0; e < n_exp; ++e) {
                    cs[size_t(e)] = cnts[size_t(e)];
                    for (int i = 0; i < cnts[size_t(e)]; ++i) gs[size_t(e) * size_t(cap) + size_t(i)] = total++;
                }
                std::vector<__half> x(size_t(total) * cols);
                for (auto & v : x) v = __float2half(rnd(rng));
                Device<__half> dx(x.size()); dx.put(x);
                Device<int> dgs(gs.size()); dgs.put(gs);
                const size_t el = size_t(total) * rows;
                Device<__nv_bfloat16> y0(el), y1(el);
                check(cudaMemsetAsync(y0.p, 0xA5, el * 2, st));
                check(cudaMemsetAsync(y1.p, 0x5A, el * 2, st));
                require(wf->expert_gemm_with_host_counts(ref, dx.p, y0.p, rows, nullptr, cs.data(), dgs.p, cap, n_exp,
                                                         1, true, st),
                        label);
                require(wf->expert_gemm_with_host_counts(bank, dx.p, y1.p, rows, nullptr, cs.data(), dgs.p, cap, n_exp,
                                                         1, true, st),
                        label);
                check(cudaStreamSynchronize(st));
                wf->check_expert_slots();
                const auto a = y0.get(el), b = y1.get(el);
                require(std::memcmp(a.data(), b.data(), el * 2) == 0, label);
            }
            for (void * p : ref_allocs) cudaFree(p);
            ref_allocs.clear();
        };

        run_mixed_case({2, 3, 4, 5, 6, 7, 8, 10}, {10, 40, 85, 12, 50, 90, 8, 45}, 96,
                       "mixed-width 8-codec wide64/wide128 (KH=7) coalesced gemm == descriptor bit-for-bit");

        const int kh_all[8] = {2, 3, 4, 5, 6, 7, 8, 10};
        constexpr int kPerCodec = 9;  // > kMaxWideParts (8) -> xw_pmoe_promote_narrow_tails() == false on any GPU
        std::vector<int> nar_khs, nar_cnts;
        nar_khs.reserve(8 * kPerCodec);
        nar_cnts.reserve(8 * kPerCodec);
        for (int c = 0; c < 8; ++c) {
            for (int k = 0; k < kPerCodec; ++k) {
                nar_khs.push_back(kh_all[c]);
                nar_cnts.push_back(1 + ((c * kPerCodec + k) * 5) % 16);
            }
        }
        run_mixed_case(nar_khs, nar_cnts, 16,
                       "mixed-width 8-codec narrow16 (>8 experts/codec) coalesced gemm == descriptor bit-for-bit");
    }
    check(cudaStreamDestroy(ms));
    check(cudaStreamDestroy(st));
}

int main() try {
    tqllm::skip_test_without_mma("x3_padded_bank");
    padded_bank({2, 3, 4, 5});
    padded_bank({2, 5, 12, 16});  // up to K 8.0, which skips the widths between 6.0 and 8.0
    std::puts("X3 padded expert bank (mixed widths: evictions, copy-back, rebuild, transient scratch, grouped prompt) PASS");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
