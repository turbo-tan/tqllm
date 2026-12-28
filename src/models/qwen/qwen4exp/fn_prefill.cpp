// Flash-Next layer-major prefill: dense sub-chunks, then the routed experts once per layer from the expert banks and the staged groups.
#include "debug.hpp"
#include "fn_model.hpp"
#include "fn_ablate.hpp"
#include "fnt.cuh"
#include "volta_expert.hpp"
#include "decode_rules.hpp"
#include "prefill_plan.hpp"
#include "host_expert_tier.hpp"
#include "expert_run_copy.hpp"
#include "routed_work.hpp"
#include "formats/weight/nvfp4_mma_experts.cuh"

std::vector<int> DecodeModel::stage_plan(const MixedExpertCache & cache, int layer) {
    std::vector<int> plan; const bool bank = cache.bank_ready(layer);
    for (int e = 0; e < cache.experts(); ++e) if (!bank || !cache.resident(layer, e)) plan.push_back(e);
    return plan;
}

void DecodeModel::stage_alloc(PrefillStage & st, size_t need, int K) {
    if (st.half_bytes >= need && st.K == K) return;
    ck(cudaDeviceSynchronize());
    for (auto & hp : st.half) if (hp) { ck(cudaFree(hp)); hp = nullptr; }
    // + a tail: MMQ reads the last row up to a multiple of 512 columns (a 640-column IQ4_NL down row ran off the end)
    for (auto & hp : st.half) {
        const size_t bytes = need + (size_t(64) << 10);
        if (cudaMalloc(reinterpret_cast<void **>(&hp), bytes) != cudaSuccess) {
            (void) cudaGetLastError();  // blocks freed to the async pool are not visible to cudaMalloc until trimmed
            ck(tqllm::trim_device_pool());
            ck(cudaMalloc(reinterpret_cast<void **>(&hp), bytes));
        }
    }
    st.half_bytes = need; st.K = K; st.layer = -1;
    st.wave[0] = st.wave[1] = {};
    if (!st.copy) {
        ck(cudaStreamCreateWithFlags(&st.copy, cudaStreamNonBlocking));
        for (int b = 0; b < 2; ++b) { ck(cudaEventCreateWithFlags(&st.ready[b], cudaEventDisableTiming)); ck(cudaEventCreateWithFlags(&st.done[b], cudaEventDisableTiming)); }
    }
    for (int b = 0; b < 2; ++b) ck(cudaEventRecord(st.done[b], nullptr));
}

// the pinned host ring: both halves of `need` bytes (grown after every copy and read-ahead from it is done)
static void ring_grow(DecodeModel::PrefillStage & st, size_t need) {
    (void) tqllm::grow_prefill_ring(
        st.ring_half_bytes(), need, st.ring_layer, st.pre_layer, st.pre_read, st.ring_have,
        [&] { if (st.pre.valid()) st.pre.get(); },
        [&](size_t n) { for (auto & r : st.ring) (void)r.take(n, "Flash-Next expert read ring"); });
}

static size_t layer_stage_need(const MixedExpertCache & cache, int layer, int K) {
    if (K <= 0) return 0;
    const auto lay = cache.bank_layout(layer);
    const auto cost = cache.layer_bank_bytes(layer);
    if (cost.sized && !lay.piece[1] && !lay.piece[3] && !lay.piece[5])
        return tqllm::compact_stage_need(*cost.sized, K);
    return tqllm::stage_need(lay.piece, K);
}

static tqllm::StagedBlock<uint64_t> & take_meta_block(DecodeModel::PrefillStage & st, size_t words) {
    for (auto & blk : st.meta_ring) {
        if (blk.copied.done("Flash-Next compact stage meta")) {
            blk.take(words, "Flash-Next compact stage meta");
            return blk;
        }
    }
    st.meta_ring.emplace_back();
    st.meta_ring.back().take(words, "Flash-Next compact stage meta");
    return st.meta_ring.back();
}

void DecodeModel::stage_upload(PrefillStage & st, MixedExpertCache & cache, int layer, int g) {
    const auto lay = cache.bank_layout(layer);
    const auto cost = cache.layer_bank_bytes(layer);
    const bool compact = cost.sized && !lay.piece[1] && !lay.piece[3] && !lay.piece[5];
    size_t off[6]; stage_offsets(lay, st.K, off);
    const int b = (g + st.half0) & 1; ck(cudaStreamWaitEvent(st.copy, st.done[b], 0));
    const size_t g0 = size_t(g) * st.K, g1 = std::min(st.plan.size(), g0 + size_t(st.K));
    const size_t W = g1 > g0 ? g1 - g0 : 0;
    auto & wv = st.wave[b]; wv = {};
    tqllm::StagedBlock<uint64_t> * meta_blk = nullptr;
    uint64_t * meta_h = nullptr;
    size_t meta_stride = 0;
    if (compact && W > 0) {
        meta_stride = align256(W * sizeof(uint64_t)) / sizeof(uint64_t);
        meta_blk = &take_meta_block(st, 3 * meta_stride);
        meta_h = meta_blk->host.data();
        wv.compact = true;
        size_t cur = 0;
        for (int q = 0; q < 3; ++q) {
            wv.piece_off[q] = cur;
            size_t q_off = 0;
            for (size_t k = 0; k < W; ++k) {
                meta_h[size_t(q) * meta_stride + k] = uint64_t(q_off);
                q_off += (size_t(cost.sized->of(st.plan[g0 + k])[size_t(q)]) + 15) & ~size_t(15);
            }
            cur += align256(q_off);
        }
        for (int q = 0; q < 3; ++q) { wv.meta_off[q] = cur; cur += meta_stride * sizeof(uint64_t); }
        require(cur <= st.half_bytes, "layer-major prefill: compact staging bank too small for wave");
    }
    auto upload_compact = [&](const char * src_blk, size_t k, int e) {
        size_t po = 0;
        for (int q = 0; q < 3; ++q) {
            const size_t sz = size_t(cost.sized->of(e)[size_t(q)]);
            if (sz) ck(cudaMemcpyAsync(st.half[b] + wv.piece_off[q] + meta_h[size_t(q) * meta_stride + k], src_blk + po, sz, cudaMemcpyHostToDevice, st.copy));
            po += lay.piece[2 * q];
            st.copy_bytes += double(sz);
        }
    };
    auto finish_compact_meta = [&] {
        if (!wv.compact) return;
        ck(cudaMemcpyAsync(st.half[b] + wv.meta_off[0], meta_h, 3 * meta_stride * sizeof(uint64_t), cudaMemcpyHostToDevice, st.copy));
        meta_blk->copied.record(st.copy, "Flash-Next compact stage meta");
    };
    if (lay.host_tier) {  // per-expert blocks: the tier's, or read from the drive into the ring
        HostExpertTier & tier = *cache.host_tier();
        // layer-outer: the layer's ring half holds every expert read for it (slot = expert id), so its later chunks
        // upload them again from RAM; else this staging half's ring packs only this wave's cold reads contiguously
        const bool whole = st.outer && st.ring_layer == layer;
        const int rb = whole ? (layer & 1) : b;
        cache.tier_before(st.copy);  // an evicted expert's device-to-host copy into the tier lands before it is read here
        std::vector<const char *> src(W, nullptr);
        std::vector<uint8_t> from_ring(W, 0u);
        std::vector<int> cold;
        std::vector<size_t> cold_pos;
        bool used_ring = false;
        for (size_t r = g0; r < g1; ++r) {
            const int e = st.plan[r];
            const size_t k = r - g0;
            if (const char * p = tier.find(layer, e)) {
                src[k] = p;
            } else if (whole && size_t(e) < st.ring_have.size() && st.ring_have[size_t(e)]) {
                src[k] = st.ring[rb].host.data() + size_t(e) * lay.block;
                from_ring[k] = 1u;
                used_ring = true;
            } else {
                cold.push_back(e);
                cold_pos.push_back(k);
                from_ring[k] = 1u;
            }
        }
        if (!cold.empty()) {
            std::vector<char *> into;
            into.reserve(cold.size());
            if (!whole) {
                if (st.pre.valid()) st.pre.get();
                ring_grow(st, cold.size() * lay.block);
                st.ring[b].copied.wait("Flash-Next expert read ring");  // this half's last upload has read it
                for (size_t i = 0; i < cold.size(); ++i) {
                    char * slot = st.ring[b].host.data() + i * lay.block;
                    into.push_back(slot);
                    src[cold_pos[i]] = slot;
                }
            } else {
                const size_t full = size_t(cache.experts()) * lay.block;
                if (st.ring_half_bytes() < full || st.ring_have.size() < size_t(cache.experts())) {
                    if (st.pre.valid()) st.pre.get();
                    ring_grow(st, full);
                    st.ring[rb].copied.wait("Flash-Next expert read ring");
                    st.ring_have.assign(size_t(cache.experts()), 0);
                    st.ring_layer = layer;
                }
                for (size_t i = 0; i < cold.size(); ++i) {
                    const int e = cold[i];
                    char * slot = st.ring[rb].host.data() + size_t(e) * lay.block;
                    into.push_back(slot);
                    src[cold_pos[i]] = slot;
                    st.ring_have[size_t(e)] = 1;
                }
            }
            used_ring = true;
            tier.read_into(layer, cold, into);
        }
        if (wv.compact) {
            for (size_t r = g0; r < g1; ++r) upload_compact(src[r - g0], r - g0, st.plan[r]);
            finish_compact_meta();
        } else {
            // neighbours in the tier or packed consecutively in the ring go in one call per part
            for (size_t r = g0, n = 0; r < g1; r += n) {
                const size_t k = r - g0;
                const size_t held = from_ring[k] ? 0u : tier.held_run(layer, st.plan, r, g1);
                if (held > 0) {
                    n = held;
                    ck(tqllm::upload_expert_run(src[k], n, tier.block_bytes(layer), lay.piece, st.half[b], off, k, st.copy));
                } else {
                    size_t lim = 1;
                    while (k + lim < W && from_ring[k + lim]) ++lim;
                    n = std::max<size_t>(1, tqllm::contiguous_ptr_run(src.data() + k, lim, lay.block));
                    ck(tqllm::upload_expert_run(src[k], n, lay.block, lay.piece, st.half[b], off, k, st.copy));
                }
            }
            st.copy_bytes += double(W) * lay.block;
        }
        ck(cudaEventRecord(st.ready[b], st.copy));
        if (used_ring) st.ring[rb].copied.record(st.copy, "Flash-Next expert read ring");
        cache.tier_after(st.ready[b]);  // the tier reuses the blocks read here only after these copies
        return;
    }
    if (wv.compact) {
        for (size_t r = g0; r < g1; ++r) {
            const int e = st.plan[r];
            upload_compact(lay.src0 + size_t(e) * lay.block, r - g0, e);
        }
        finish_compact_meta();
    } else {
        for (size_t r0 = g0; r0 < g1;) {
            size_t r1 = r0 + 1; while (r1 < g1 && st.plan[r1] == st.plan[r1 - 1] + 1) ++r1;
            ck(tqllm::upload_expert_run(lay.src0 + size_t(st.plan[r0]) * lay.block, r1 - r0, lay.block, lay.piece, st.half[b], off, r0 - g0, st.copy));
            st.copy_bytes += double(r1 - r0) * lay.block; r0 = r1;
        }
    }
    ck(cudaEventRecord(st.ready[b], st.copy));
}

// layer-outer with a host tier: `layer`'s ring half takes its streamed experts (slot = expert id). Once every upload of
// the layer two back (the same half) is done, the half is this layer's: its read-ahead (if it ran) is kept. When every
// expert in `plan` is already resident in the tier, skips growing and syncing the ring altogether.
static void ring_take(DecodeModel::PrefillStage & st, MixedExpertCache & cache, int layer, size_t block,
                      const std::vector<int> & plan) {
    const int rb = layer & 1;
    if (st.pre_layer == layer) {
        if (st.pre.valid()) st.pre.get();
        st.ring_have = st.pre_read;
    } else {
        HostExpertTier & tier = *cache.host_tier();
        bool any_cold = false;
        for (int e : plan) if (tier.peek(layer, e) < 0) { any_cold = true; break; }
        if (any_cold) {
            if (st.pre.valid()) st.pre.get();
            ring_grow(st, size_t(cache.experts()) * block);
            st.ring[rb].copied.wait("Flash-Next expert read ring");
            st.ring_have.assign(size_t(cache.experts()), 0);
        } else {
            st.ring_have.clear();
        }
    }
    st.pre_layer = -1; st.ring_layer = layer;
}

void DecodeModel::stage_prefetch(PrefillStage & st, MixedExpertCache & cache, int layer) {
    if (!st.outer || layer >= cache.layers() || !st.copy || !cache.has_layout(layer)) return;
    const auto lay = cache.bank_layout(layer);
    if (!lay.host_tier || st.layer == layer || st.ring_layer == layer) return;
    HostExpertTier & tier = *cache.host_tier();
    std::vector<int> ids;
    for (int e : stage_plan(cache, layer)) if (tier.peek(layer, e) < 0) ids.push_back(e);
    if (ids.empty()) return;
    if (st.pre.valid()) st.pre.get();
    if (st.ring_half_bytes() < size_t(cache.experts()) * lay.block) return;  // grown when the layer is staged
    const int rb = layer & 1;
    st.ring[rb].copied.wait("Flash-Next expert read ring");  // the uploads of the layer two back read this half
    st.pre_read.assign(size_t(cache.experts()), 0);
    std::vector<char *> into;
    into.reserve(ids.size());
    for (int e : ids) {
        into.push_back(st.ring[rb].host.data() + size_t(e) * lay.block);
        st.pre_read[size_t(e)] = 1;
    }
    st.pre_layer = layer;
    st.pre = std::async(std::launch::async, [&tier, layer, ids = std::move(ids), into = std::move(into)] { tier.read_into(layer, ids, into); });
}

void DecodeModel::stage_restart(PrefillStage & st, MixedExpertCache & cache, int layer) {
    if (st.K <= 0 || st.layer != layer || st.cache != &cache || st.plan.size() <= size_t(st.K)) return;  // one group stays staged
    st.plan = stage_plan(cache, layer); st.issued = 0;
    const int groups = st.K > 0 ? int((st.plan.size() + size_t(st.K) - 1) / size_t(st.K)) : 0;
    for (; st.issued < std::min(groups, 2); ++st.issued) stage_upload(st, cache, layer, st.issued);
}

void DecodeModel::stage_begin(PrefillStage & st, MixedExpertCache & cache, int layer) {
    if (st.layer == layer && st.cache == &cache) return;
    st.cache = &cache; st.layer = layer; st.issued = 0;
    st.half0 = st.K >= cache.experts() ? (layer & 1) : 0;  // a whole layer per group (layer-outer): the layers alternate halves
    // no prepacked file (a GB10 keeps every expert in its bank): nothing to stage, prefill_layer fills the bank instead
    const auto lay = cache.bank_layout(layer);
    if (!lay.streamable()) { st.plan.clear(); return; }
    const size_t need = layer_stage_need(cache, layer, st.K);
    if (need > st.half_bytes) { stage_alloc(st, need, st.K); st.cache = &cache; st.layer = layer; st.issued = 0; }  // before any upload
    st.plan = stage_plan(cache, layer);
    if (st.outer && lay.host_tier) ring_take(st, cache, layer, lay.block, st.plan);
    const int groups = st.K > 0 ? int((st.plan.size() + size_t(st.K) - 1) / size_t(st.K)) : 0;
    for (; st.issued < std::min(groups, 2); ++st.issued) stage_upload(st, cache, layer, st.issued);
}

void DecodeModel::release_prefill() {
    const bool keep = tqllm::flashnext::keep_prefill_buffers(cp.run.unified_memory, tqllm::device_free_bytes());  // decode_rules.hpp
    if (!keep) cp.rt.dhc.release();
    ck(cudaDeviceSynchronize());
    if (cp.release_fp8_if_needed(keep) > 0) ++cp.rt.kv_epoch;
    cp.rt.fp8_planned = false; cp.rt.fp8_plan = {};
    {   // this sequence's layer-major buffers always go (np 8 x ~1 GB at a 16K chunk if every slot kept its own)
        pf_inject.reset(); pf_weights.reset(); pf_sw.reset(); pf_sd.reset(); pf_xr.reset(); pf_ax.reset();
        pf_routed.reset(); pf_idx.reset(); pf_eg.reset(); pf_eu.reset(); pf_ed.reset(); pf_xr_f32.reset();
        pf_xq.reset(); pf_axq.reset(); pf_xs.reset(); pf_axs.reset(); pf_xsum.reset(); pf_axsum.reset();
    }
    auto & st = stage();
    if (!keep) { for (auto & hp : st.half) if (hp) { ck(cudaFree(hp)); hp = nullptr; } st.half_bytes = 0; st.K = 0; st.wave[0] = st.wave[1] = {}; }
    if (st.pre.valid()) st.pre.get();
    st.layer = -1; st.cache = nullptr; st.plan.clear(); st.issued = 0; st.pre_layer = -1; st.ring_layer = -1;
    if (!keep) { cp.rt.qsa_batch.reset(); tqllm_cuda::fn_gdn_release_workspaces(); }
    ++cp.rt.prefill_epoch;
    if (res_keep && res_keep->count > size_t(64) * width) { PersistentAlloc keep; res_keep.reset(); res_keep = std::make_unique<Device<float>>(size_t(64) * width); }
    res_keep_b.reset();
    if (tqllm::driver_free_bytes() < cp.rt.trim_below) ck(tqllm::trim_device_pool());
}

void DecodeModel::sync_refill_counts(const MixedExpertCache & cache) {
    if (!pf_refill_dev || std::none_of(pf_refill_dirty.begin(), pf_refill_dirty.end(), [](char c) { return c != 0; })) return;
    const int E = c.experts;
    std::vector<int> host(size_t(c.layers) * 2 * size_t(E));
    ck(cudaMemcpy(host.data(), pf_refill_dev->p, host.size() * sizeof(int), cudaMemcpyDeviceToHost));
    for (int l = 0; l < c.layers; ++l) {
        if (size_t(l) >= pf_refill_dirty.size() || !pf_refill_dirty[size_t(l)]) continue;
        const int * base = host.data() + size_t(l) * 2 * size_t(E);
        std::vector<int> cnt(base, base + E), tail_cnt(base + E, base + 2 * E);
        size_t tail_nz = 0;
        for (int e = 0; e < E; ++e) if (tail_cnt[size_t(e)] && !(cp.rt.cpu_owned && tqllm::flashnext::cpu_owned(l, e))) ++tail_nz;
        pf_refill[l] = tqllm::flashnext::bank_experts_tail(tail_cnt, cnt, l, size_t(cache.slots(l)), cp.rt.cpu_owned);
        pf_refill_tail[l] = tail_nz;
        pf_refill_dirty[size_t(l)] = 0;
    }
}

void DecodeModel::prefill_layer(int layer, float * wide, int n, const float * ple_rows, MixedExpertCache & cache, AttentionState * att_override,
                                __nv_bfloat16 * wide_b, int state_slot, int loop_pass, int next_layer) {
    const int sub = std::max(16, cp.rt.sub_req > 0 ? std::min(cp.run.tune.sub, cp.rt.sub_req) : cp.run.tune.sub),
              stage_k = cp.rt.prefill_stage < 0 ? 0 : (cp.rt.prefill_stage > 0 ? cp.rt.prefill_stage : cp.run.tune.stage);
    const int K = c.topk, A = n * K, E = c.experts, ff = c.expert_ff;
    const int one_pass_lim = std::max(sub, cp.rt.dhc.one_pass_max);
    struct OnePass { bool & f; OnePass(bool & g, bool v) : f(g) { f = v; } ~OnePass() { f = false; } } one_pass{cp.rt.dhc.one_pass, n <= one_pass_lim};
    auto & st = stage();
    st.blocks = cp.rt.expert_blocks ? &cp.rt.expert_blocks : nullptr;
    auto stage_early = [&](int l) {
        return cache.bank_ready(l) || (size_t(l) < pf_borrowed.size() && pf_borrowed[size_t(l)] && cache.has_layout(l));
    };
    const bool bank_can_hold_all = cache.bank_ready(layer) && cache.slots(layer) >= E;
    const bool needs_stage = stage_k > 0 && !bank_can_hold_all;
    if (needs_stage && (!st.copy || st.K != stage_k)) {  // staging banks sized for the largest expert block of any layer
        size_t need = 0;
        for (int l = 0; l < c.layers; ++l) {
            if (!cache.bank_ready(l) && !cache.has_layout(l)) continue;
            need = std::max(need, layer_stage_need(cache, l, stage_k));
        }
        if (need) stage_alloc(st, need, stage_k);
    }
    grow(pf_inject, size_t(n) * c.hc); grow(pf_weights, size_t(A)); grow(pf_sw, size_t(n)); grow(pf_xr, size_t(n) * h);
    grow(pf_routed, size_t(A));
    if (tqllm::has_mma_m16n8()) { grow(pf_eg, size_t(A) * ff); grow(pf_eu, size_t(A) * ff); grow(pf_ax, size_t(A) * ff); }
    grow(pf_ed, size_t(A) * h); grow(pf_sd, size_t(n) * h);
    static const int pf_int8 = std::getenv("TQFN_PREFILL_INT8") ? std::atoi(std::getenv("TQFN_PREFILL_INT8")) : 0;  // 1 per-32 scales, 2 per token
    if (pf_int8) { grow(pf_xq, size_t(n) * h); grow(pf_xs, size_t(n) * (h / 32)); grow(pf_xsum, size_t(n) * (h / 32) * 2);
                   grow(pf_axq, size_t(A) * ff); grow(pf_axs, size_t(A) * (ff / 32)); grow(pf_axsum, size_t(A) * (ff / 32) * 2); }
    // a layer's streamed experts are queued before its routing is known (borrowed layers too: no bank, every expert
    // streamed), so their copies overlap the dense part instead of starting after the routing readback
    if (needs_stage && st.copy && stage_early(layer)) stage_begin(st, cache, layer);  // usually queued by the previous layer already
    if (tqllm::debug_on("mem")) {
        size_t fr = 0, tot = 0; ck(cudaMemGetInfo(&fr, &tot));
        cudaMemPool_t pool; uint64_t res = 0, used = 0; ck(cudaDeviceGetDefaultMemPool(&pool, 0));
        ck(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &res)); ck(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
        std::fprintf(stderr, "MEM layer %d n %d free %.0f MB banks %.0f MB staging %.0f MB pool %.0f/%.0f MB dev %.0f MB\n", layer, n,
                     fr / 1048576.0, cache.stats().device_bytes / 1048576.0, 2.0 * st.half_bytes / 1048576.0, used / 1048576.0,
                     res / 1048576.0, tqllm_cuda::dev_bytes_counter().load() / 1048576.0);
    }
    using lclk = std::chrono::steady_clock; const auto lt0 = lclk::now(); double lt[4] = {};
    auto lmark = [&](int i) { if (!kPrefillLog) return; ck(cudaDeviceSynchronize()); lt[i] = std::chrono::duration<double, std::milli>(lclk::now() - lt0).count(); };
    if (st.ids_host.size() < size_t(A)) st.ids_host.reserve(std::max({size_t(A), 2 * st.ids_host.size(), size_t(1) << 20}), "Flash-Next routed ids");
    const auto * ef = tqllm::expert_weight_format(cp.expert_type(layer, 0));
    const bool a8_experts = ef && ef->has_expert_a8();
    if (a8_experts) grow(pf_xr_f32, size_t(n) * h);
    const PrefillSink base{wide, pf_inject->p, pf_xr->p, pf_routed->p, pf_weights->p, pf_sw->p, pf_sd->p, 0,
                           wide_b, a8_experts ? pf_xr_f32->p : nullptr};
    const bool cut = !state_cuts.empty() && on_state_cut && !att_override; cut_calls += cut;
    const bool split_volta_tail = !tqllm::has_mma_m16n8() && (n > sub || (!cut && n > 1536));
    const int n_subs = split_volta_tail ? std::max(2, (n + sub - 1) / sub) : 1;
    const int sub_bal = (!cut && n_subs > 1) ? (n + n_subs - 1) / n_subs : sub;
    for (int d = 0; d < n; d += sub_bal) {
        const int nd = std::min(sub_bal, n - d); ArenaMark scratch;
        auto rows = std::make_unique<Device<float>>(Device<float>::View{}, wide ? wide + size_t(d) * width : nullptr, size_t(nd) * width);
        PrefillSink sk = base; sk.off = d;
        layer_forward(layer, rows, nd, ple_rows ? ple_rows + size_t(d) * h : nullptr, att_override, cache, nullptr, &sk,
                      nullptr, 0, nullptr, nullptr, state_slot, loop_pass);
        if (cut) for (const auto & [off, w] : state_cuts) if (d + nd == off) { on_state_cut(layer, w); ++cut_fired[w & 1]; }
    }
    lmark(0);
    const FnGateA8 gate_a8(cp.a8_gate_input(layer), base.xr_f32, n);
    const bool borrowed = size_t(layer) < pf_borrowed.size() && pf_borrowed[size_t(layer)] && cache.has_layout(layer);
    auto lay = cache.bank_ready(layer) || cache.has_layout(layer) ? cache.bank_layout(layer) : MixedExpertCache::BankLayout{};
    struct Pass { int W, cap; size_t at; std::vector<int> slot_of; };
    std::vector<Pass> passes; size_t total = 0;
    std::vector<int> hot; int groups = 0; std::vector<std::vector<int>> hot_passes;
    bool temp_bank = false;
    bool gpu_resident_pass = false;
    bool gpu_staged_pass = false;
    if (!pf_int8 && !tqllm::debug_cstr("pf_mmq_check") && n <= 8192 && tqllm::has_mma_m16n8() &&
        (cache.bank_ready(layer) || cache.has_layout(layer))) {
        const Mat bm0 = cache.bank_mat(layer, 0), bm1 = cache.bank_mat(layer, 1), bm2 = cache.bank_mat(layer, 2);
        const bool all_a8 = a8_experts && bm0.fmt && bm1.fmt && bm2.fmt &&
            bm0.fmt->has_expert_a8() && bm1.fmt->has_expert_a8() && bm2.fmt->has_expert_a8();
        const bool all_nvf4 = !all_a8 && tqllm_cuda::nvfp4_mma_available() &&
            bm0.fmt && bm1.fmt && bm2.fmt &&
            bm0.fmt->u4h_id() == 16 && bm1.fmt->u4h_id() == 16 && bm2.fmt->u4h_id() == 16 &&
            (ff % 128 == 0) && (h % 128 == 0);
        const bool all_mmq = !all_a8 && !all_nvf4 && bm0.fmt && bm1.fmt && bm2.fmt &&
            bm0.fmt->u4h_id() != 16 && bm1.fmt->u4h_id() != 16 && bm2.fmt->u4h_id() != 16 &&
            tqllm_cuda::mmq_supports(bm0.fmt->u4h_id(), bm0.cols) &&
            tqllm_cuda::mmq_supports(bm1.fmt->u4h_id(), bm1.cols) &&
            tqllm_cuda::mmq_supports(bm2.fmt->u4h_id(), bm2.cols) &&
            tqllm_cuda::mmq_act_layout(bm1.fmt->u4h_id()) == tqllm_cuda::mmq_act_layout(bm0.fmt->u4h_id());
        if (bank_can_hold_all && !borrowed && !needs_stage && (all_mmq || all_a8 || all_nvf4)) {
            static std::vector<int> slot_of;
            if (cache.full_bank(layer, slot_of)) {
                gpu_resident_pass = true;
                static std::map<std::pair<const MixedExpertCache *, int>, std::pair<uint64_t, std::unique_ptr<Device<int>>>> res_slot_cache;
                const uint64_t sig = cache.stats().bank_builds ^ (cache.stats().bank_drops << 32);
                auto & ent = res_slot_cache[{&cache, layer}];
                if (!ent.second || ent.second->count != size_t(E) || ent.first != sig) {
                    PersistentAlloc keep;
                    ent.second = std::make_unique<Device<int>>(size_t(E));
                    ent.second->put(slot_of);
                    ent.first = sig;
                }
                total = size_t(E) * (1 + size_t(n));
                grow(pf_idx, total);
                tqllm_cuda::mmq_build_resident_pass(pf_routed->p, A, ent.second->p, E, n, pf_idx->p, pf_idx->p + E, nullptr);
                passes.push_back({E, n, 0, {}});
                hot.push_back(0);
                hot_passes.push_back({0});
            }
        } else if (all_mmq && borrowed && !cache.bank_ready(layer) && needs_stage && stage_k > 0 && stage_k <= E &&
                   lay.streamable() && !cp.rt.cpu_owned && st.layer == layer && st.cache == &cache && st.K == stage_k) {
            gpu_staged_pass = true;
            if (!pf_refill_dev || pf_refill_dev->count < size_t(c.layers) * 2 * size_t(E)) {
                PersistentAlloc keep;
                pf_refill_dev = std::make_unique<Device<int>>(size_t(c.layers) * 2 * size_t(E));
            }
            if (pf_refill_dirty.size() < size_t(c.layers)) pf_refill_dirty.assign(size_t(c.layers), 0);
            total = size_t(E) * (1 + size_t(n));
            grow(pf_idx, total);
            int * d_cnt = pf_refill_dev->p + size_t(layer) * 2 * size_t(E);
            tqllm_cuda::mmq_build_staged_passes(pf_routed->p, A, tqllm::route_tail_start(n, K), E, stage_k, n,
                                                pf_idx->p, d_cnt, d_cnt + E, nullptr);
            pf_refill_dirty[size_t(layer)] = 1;
            groups = (E + stage_k - 1) / stage_k;
            for (int g = 0; g < groups; ++g) {
                const int wg = std::min(stage_k, E - g * stage_k);
                passes.push_back({wg, n, size_t(g) * size_t(stage_k) * (1 + size_t(n)), {}});
            }
        }
    }
    if (!gpu_resident_pass && !gpu_staged_pass) {
    if (size_t(layer) < pf_refill_dirty.size()) pf_refill_dirty[size_t(layer)] = 0;
    ck(cudaMemcpyAsync(st.ids_host.data(), pf_routed->p, size_t(A) * 4, cudaMemcpyDeviceToHost, nullptr)); ck(cudaStreamSynchronize(nullptr));
    ck(cudaGetLastError());  // a launch that failed (full device) leaves stale routing behind: stop before it is used
    const int * ids = st.ids_host.data();
    tqllm::RouteCounts routed;
    routed.count(ids, size_t(A), E, tqllm::route_tail_start(n, K), "layer-major prefill");
    const std::vector<int> & cnt = routed.total, & tail_cnt = routed.tail;
    if (!cache.bank_ready(layer) && borrowed && stage_k > 0) {  // every routed expert from staging; selective tail refill after prompt
        size_t tail_nz = 0;
        for (int e = 0; e < E; ++e) if (tail_cnt[size_t(e)] && !(cp.rt.cpu_owned && tqllm::flashnext::cpu_owned(layer, e))) ++tail_nz;
        pf_refill[layer] = tqllm::flashnext::bank_experts_tail(tail_cnt, cnt, layer, size_t(cache.slots(layer)), cp.rt.cpu_owned);
        pf_refill_tail[layer] = tail_nz;
        const size_t need = layer_stage_need(cache, layer, stage_k);
        if (!st.copy || st.K != stage_k || need > st.half_bytes) stage_alloc(st, std::max(st.half_bytes, need), stage_k);
        if (st.layer != layer || st.cache != &cache) { st.cache = &cache; st.layer = layer; st.plan.clear(); st.issued = 0; }
    } else if (!cache.bank_ready(layer)) {  // first use of this layer: its bank takes the most routed experts (later decode hits)
        std::vector<int> top = tqllm::flashnext::bank_experts(cnt, layer, size_t(cache.plan_slots(layer)), cp.rt.cpu_owned);
        top = cache.fit_subset(layer, top); std::sort(top.begin(), top.end());
        cache.prepare_for_compute(layer, top); ck(cudaStreamSynchronize(nullptr));
        if (stage_k > 0) {
            const size_t need = layer_stage_need(cache, layer, stage_k);
            if (!st.copy || st.K != stage_k || need > st.half_bytes) stage_alloc(st, std::max(st.half_bytes, need), stage_k);
            stage_begin(st, cache, layer);
        }
    }
    const auto b_lay = cache.bank_layout(layer);
    if (a8_experts && !lay.block) lay = b_lay;  // the first prepare above established the padded slot strides
    const size_t need = (needs_stage && st.K > 0) ? layer_stage_need(cache, layer, st.K) : 0;
    require(need <= st.half_bytes, "layer-major prefill: staging bank too small for this layer");
    // the groups already queued stay (copied before the routing was known); the rest of the plan is the routed experts
    // the bank does not hold. Discard any stale plan left by an earlier layer when this layer did not call stage_begin
    // (e.g. a full-bank layer following a partial-bank or borrowed layer).
    st.plan.resize(tqllm::stage_kept(needs_stage && st.layer == layer && st.cache == &cache, st.plan.size(), st.issued, st.K));
    if (st.plan.empty()) st.issued = 0;
    std::vector<char> planned(size_t(E), 0); for (int e : st.plan) planned[size_t(e)] = 1;
    const bool stream_misses = needs_stage && b_lay.streamable();
    for (int e = 0; e < E; ++e) if (cnt[size_t(e)] && !planned[size_t(e)])
        (!stream_misses || cache.resident(layer, e) ? hot : st.plan).push_back(e);
    require(st.plan.empty() || (stream_misses && st.K == stage_k), "layer-major prefill: experts to stream but no staging workspace");
    groups = st.plan.empty() ? 0 : int((st.plan.size() + size_t(st.K) - 1) / size_t(st.K));
    for (; st.issued < std::min(groups, 2); ++st.issued) stage_upload(st, cache, layer, st.issued);
    // per-slot assignment lists of every pass, uploaded once: [counts W][groups W x cap]
    auto plan_pass = [&](const std::vector<int> & experts, const std::vector<int> & slots, int W) {
        Pass ps{W, 1, 0, std::vector<int>(size_t(E), -1)};
        for (size_t i = 0; i < experts.size(); ++i) { ps.slot_of[size_t(experts[i])] = slots[i]; ps.cap = std::max(ps.cap, cnt[size_t(experts[i])]); }
        ps.at = total; total += size_t(W) * (1 + ps.cap); passes.push_back(std::move(ps));
    };
    // experts read from the GGUF on demand: a layer whose bank the plan borrowed computes its routed experts through a small
    // temporary bank, released after its passes (a bank sized to the free memory took the room the plan counted on: "out
    // of memory: attention KV page", .77 8.5K prompt); the refill after the prompt rebuilds it
    constexpr int kTempBankSlots = 64;
    temp_bank = !b_lay.streamable() && borrowed && !cache.bank_ready(layer) && !hot.empty();
    const int bank_cap = hot.empty() ? 0 : temp_bank ? cache.temporary_bank_slots(layer, kTempBankSlots) : cache.plan_slots(layer);
    hot_passes = tqllm::flashnext::bank_passes(hot, size_t(bank_cap), [&](int e) { return cache.resident(layer, e); },
        [&](const std::vector<int> & ids, size_t first, size_t count) { return cache.fit_prefix(layer, ids, first, count, bank_cap); });
    require(hot_passes.size() == 1 || groups == 0, "layer-major prefill: bank passes beside staged experts");
    if (!hot.empty()) {
        const auto slots = cache.prepare_for_compute(layer, hot_passes[0], temp_bank ? bank_cap : 0);
        plan_pass(hot_passes[0], slots, bank_cap);
    }
    for (int g = 0; g < groups; ++g) {
        const size_t g0 = size_t(g) * st.K, g1 = std::min(st.plan.size(), g0 + size_t(st.K));
        std::vector<int> ex, sl;
        for (size_t i = g0; i < g1; ++i) if (cnt[size_t(st.plan[i])]) { ex.push_back(st.plan[i]); sl.push_back(int(i - g0)); }
        plan_pass(ex, sl, st.K);
    }
    if (st.idx_host.size() < total) st.idx_host.reserve(std::max({total, 2 * st.idx_host.size(), size_t(4) << 20}), "Flash-Next pass lists");
    {   std::vector<tqllm::PassSlots> ps; for (const auto & p : passes) ps.push_back({p.W, p.cap, p.at, p.slot_of.data()});
        tqllm::fill_pass_lists(ids, A, E, ps, st.idx_host.data()); }
    grow(pf_idx, total);
    ck(cudaMemcpyAsync(pf_idx->p, st.idx_host.data(), total * 4, cudaMemcpyHostToDevice, nullptr));
    }
    lmark(1);
    auto gemm = [&](const Mat & mm, const __half * x, __nv_bfloat16 * y, int rows, const Pass & ps, bool per_expert) {
        require(mm.fmt->expert_gemm(mm, x, y, rows, pf_idx->p + ps.at, pf_idx->p + ps.at + ps.W, ps.cap, ps.W, K, per_expert, nullptr),
                std::string("layer-major prefill: no grouped expert kernel for ") + mm.fmt->name() + " (TQFN_LAYER_MAJOR=0)");
    };
    if (pf_int8) tqllm_cuda::k_quant_act_rows(pf_xr->p, nullptr, nullptr, 0, 0, n, h, pf_xq->p, pf_xs->p, pf_xsum->p, nullptr, pf_int8);
    auto gemm_i8 = [&](const Mat & mm, const int8_t * xq, const float * xs, const int16_t * xsum, __nv_bfloat16 * y, int rows, const Pass & ps, bool per_expert) {
        return pf_int8 && mm.fmt->expert_gemm_i8(mm, xq, xs, xsum, y, rows, pf_idx->p + ps.at, pf_idx->p + ps.at + ps.W, ps.cap, ps.W, K, per_expert, nullptr, pf_int8);
    };
    // llama.cpp's MMQ on our banks (src/experts/mmq_experts.cu) for the formats it covers, the grouped fp16 / int8 kernels for
    // the rest. Gate/up read the layer's tokens quantised once; the down input is quantised per pass into pf_eg (dead
    // after the swiglu: the next pass rewrites its own gate rows first).
    auto mmq_on = [&](const Mat & mm) { return tqllm_cuda::mmq_supports(mm.fmt->u4h_id(), mm.cols); };
    const int gu_layout = tqllm_cuda::mmq_act_layout(cache.bank_mat(layer, 0).fmt->u4h_id());
    // the q8_1 tiles of the gate/up input and the tile lists live in the prefill arena: the dense part handed it back
    const bool nvfp4_mma_on = tqllm_cuda::nvfp4_mma_available() &&
        cache.bank_mat(layer, 0).fmt && cache.bank_mat(layer, 0).fmt->u4h_id() == 16 &&
        cache.bank_mat(layer, 1).fmt && cache.bank_mat(layer, 1).fmt->u4h_id() == 16 &&
        cache.bank_mat(layer, 2).fmt && cache.bank_mat(layer, 2).fmt->u4h_id() == 16 &&
        (ff % 128 == 0) && (h % 128 == 0);
    std::unique_ptr<Device<uint8_t>> nv_xc, nv_xs, nv_ac, nv_as;
    std::unique_ptr<Device<float>> nv_xr;
    std::unique_ptr<Device<int>> nv_ts, nv_tj, nv_tt;
    if (nvfp4_mma_on) {
        size_t nv_max_tiles = 1;
        for (const auto & ps : passes) nv_max_tiles = std::max(nv_max_tiles, size_t(A + 31) / 32 + size_t(ps.W));
        nv_xc = std::make_unique<Device<uint8_t>>(size_t(n) * (h >> 1));
        nv_xs = std::make_unique<Device<uint8_t>>(size_t(n) * (h >> 4));
        nv_xr = std::make_unique<Device<float>>(size_t(n));
        tqllm_cuda::nvfp4_quantize_act_h(pf_xr->p, n, h, nv_xc->p, nv_xs->p, nv_xr->p, nullptr);
        nv_ac = std::make_unique<Device<uint8_t>>(size_t(A) * (ff >> 1));
        nv_as = std::make_unique<Device<uint8_t>>(size_t(A) * (ff >> 4));
        nv_ts = std::make_unique<Device<int>>(nv_max_tiles);
        nv_tj = std::make_unique<Device<int>>(nv_max_tiles);
        nv_tt = std::make_unique<Device<int>>(1);
    }
    const bool need_mmq = !nvfp4_mma_on && (mmq_on(cache.bank_mat(layer, 0)) || mmq_on(cache.bank_mat(layer, 1)) || mmq_on(cache.bank_mat(layer, 2)));
    ArenaMark mmq_scratch; std::unique_ptr<Device<uint8_t>> pf_mq; std::unique_ptr<Device<int2>> pf_tiles;
    if (need_mmq) {
        size_t nt = 1;
        if (gpu_resident_pass) nt = std::max<size_t>(1, size_t(tqllm_cuda::mmq_device_tiles_bound(A, E, 8)));
        else for (const auto & ps : passes) nt = std::max(nt, size_t(tqllm_cuda::mmq_max_tiles(ps.cap, ps.W)));
        pf_mq = std::make_unique<Device<uint8_t>>(tqllm_cuda::mmq_act_bytes(n, h)); pf_tiles = std::make_unique<Device<int2>>(nt);
        tqllm_cuda::mmq_quantize_act(pf_xr->p, n, h, pf_mq ? pf_mq->p : nullptr, nullptr, gu_layout);
    }
    static int mmq_checks = tqllm::debug_cstr("pf_mmq_check") ? std::atoi(tqllm::debug_cstr("pf_mmq_check")) : 0;
    auto gemm_mmq = [&](const Mat & mm, const void * yq, int ny, int div, __nv_bfloat16 * y, int rows, const Pass & ps,
                        const __nv_bfloat16 * gate = nullptr, __half * act = nullptr, int fmt_override = -1) {
        if (!need_mmq) return false;
        const int id = fmt_override >= 0 ? fmt_override : mm.fmt->u4h_id();
        if (!tqllm_cuda::mmq_supports(id, mm.cols)) return false;
        if (div > 1 && tqllm_cuda::mmq_act_layout(id) != gu_layout) return false;
        const bool gpu_auto_pass = gpu_resident_pass || gpu_staged_pass;
        const bool ok = tqllm_cuda::mmq_expert_gemm(id, static_cast<const uint8_t *>(mm.p), mm.aux, fmt_override < 0 && cp.run.tile_experts && tqllm_cuda::tiled_block_bytes(id),
                                           rows, mm.cols, pf_idx->p + ps.at, gpu_auto_pass ? nullptr : (st.idx_host.data() + ps.at), pf_idx->p + ps.at + ps.W, ps.cap, ps.W,
                                           div, yq, ny, y, pf_tiles->p, int(pf_tiles->count), nullptr, gate, act, gpu_auto_pass ? A : 0);
        // TQLLM_DEBUG=pf_mmq_check:N: up to N MMQ GEMMs against the fp16 grouped kernel on the same pass, the first of each
        // (format, projection shape) anywhere in the model
        static std::set<std::pair<int, int>> mmq_checked;
        if (ok && mmq_checks > 0 && mmq_checked.insert({id, rows}).second) {
            --mmq_checks;
            const __half * x = div == 1 ? pf_ax->p : pf_xr->p;
            ArenaMark check_scratch;
            Device<__nv_bfloat16> ref(size_t(A) * rows);
            require(mm.fmt->expert_gemm(mm, x, ref.p, rows, pf_idx->p + ps.at, pf_idx->p + ps.at + ps.W, ps.cap, ps.W, K, div == 1, nullptr), "check: fp16 kernel");
            std::vector<__nv_bfloat16> a(size_t(A) * rows), b(a.size());
            ck(cudaMemcpy(a.data(), y, a.size() * 2, cudaMemcpyDeviceToHost)); ck(cudaMemcpy(b.data(), ref.p, b.size() * 2, cudaMemcpyDeviceToHost));
            double num = 0, den = 0; size_t cols = 0;
            const int * cn = st.idx_host.data() + ps.at, * gr = cn + ps.W;
            for (int z = 0; z < ps.W; ++z) for (int j = 0; j < cn[z]; ++j, ++cols) {
                const size_t o = size_t(gr[size_t(z) * ps.cap + j]) * rows;
                for (int r = 0; r < rows; ++r) { const double u = __bfloat162float(a[o + r]), v = __bfloat162float(b[o + r]); num += (u - v) * (u - v); den += v * v; }
            }
            std::fprintf(stderr, "MMQ_CHECK layer %d fmt %d rows %d k %d tiled %d slots %d cols %zu: rel L2 %.4g\n", layer, id, rows, mm.cols,
                         int(cp.run.tile_experts && tqllm_cuda::tiled_block_bytes(id)), ps.W, cols, std::sqrt(num / std::max(den, 1e-30)));
        }
        return ok;
    };
    const Mat m0_fmt = cache.bank_mat(layer, 0);
    const bool rot_x = !pf_int8 && !mmq_on(m0_fmt) && m0_fmt.fmt && m0_fmt.fmt->has_expert_gemm_rot();
    if (rot_x) m0_fmt.fmt->rot128_rows(pf_xr->p, pf_xr->p, n, h, nullptr);
    auto gemm_rot = [&](const Mat & mm, const __half * x, __nv_bfloat16 * y, int rows, const Pass & ps, bool per_expert) {
        if (rot_x && mm.fmt && mm.fmt->expert_gemm_rot(mm, x, y, rows, pf_idx->p + ps.at, pf_idx->p + ps.at + ps.W, ps.cap, ps.W, K, per_expert, nullptr))
            return;
        gemm(mm, x, y, rows, ps, per_expert);
    };
    auto run_pass = [&](const Mat (&m)[3], const Pass & ps) {
        const tqllm::A8ExpertRoutes routes{nullptr, pf_idx->p + ps.at, pf_idx->p + ps.at + ps.W,
                                           n, K, ps.W, ps.cap};
        if (fn_moe_a8(m[0], m[1], m[2], base.xr_f32, routes, ff, gate_a8.act, pf_ed->p,
                      pf_eg ? pf_eg->p : nullptr, pf_eu ? pf_eu->p : nullptr, pf_ax ? pf_ax->p : nullptr)) return;
        if (nvfp4_mma_on && m[0].fmt->u4h_id() == 16 && m[1].fmt->u4h_id() == 16 && m[2].fmt->u4h_id() == 16) {
            const bool tiled = cp.run.tile_experts && tqllm_cuda::tiled_block_bytes(16) != 0;
            const int bn = (n * K <= ps.W * 24) ? 32 : ((n * K <= ps.W * 72) ? 64 : 128);
            const int mt = int(size_t(A + bn - 1) / size_t(bn) + size_t(ps.W));
            tqllm_cuda::nvfp4_build_slot_tiles(pf_idx->p + ps.at, ps.W, bn, nv_ts->p, nv_tj->p, nv_tt->p, nullptr);
            tqllm_cuda::nvfp4_grouped_gateup_q(
                static_cast<const uint8_t *>(m[0].p), m[0].aux, static_cast<const uint8_t *>(m[1].p), m[1].aux,
                ff, h, tiled, nv_xc->p, nv_xs->p, nv_xr->p, K,
                pf_idx->p + ps.at, pf_idx->p + ps.at + ps.W, ps.cap, ps.W,
                nv_ts->p, nv_tj->p, mt, nv_tt->p, nv_ac->p, nv_as->p, nullptr, bn);
            tqllm_cuda::nvfp4_grouped_down(
                static_cast<const uint8_t *>(m[2].p), m[2].aux,
                h, ff, tiled, nv_ac->p, nv_as->p, nullptr,
                pf_idx->p + ps.at, pf_idx->p + ps.at + ps.W, ps.cap, ps.W,
                nv_ts->p, nv_tj->p, mt, nv_tt->p, pf_ed->p, nullptr, bn);
            return;
        }
        if (!pf_int8 && !rot_x && !tqllm::has_mma_m16n8() &&
            m[0].fmt && m[1].fmt && m[2].fmt &&
            m[0].fmt->u4h_id() >= 0 && m[1].fmt->u4h_id() >= 0 && m[2].fmt->u4h_id() >= 0) {
            if (tqllm_cuda::volta::ex_volta_prefill_pass(cp.blas(),
                    m[0].fmt->u4h_id(), static_cast<const uint8_t *>(m[0].p), m[0].aux,
                    m[1].fmt->u4h_id(), static_cast<const uint8_t *>(m[1].p), m[1].aux,
                    m[2].fmt->u4h_id(), static_cast<const uint8_t *>(m[2].p), m[2].aux,
                    pf_xr->p, pf_ed->p, ff, h, K,
                    st.idx_host.data() + ps.at, pf_idx->p + ps.at + ps.W, ps.cap, ps.W, nullptr)) return;
        }
        if (!pf_int8 && rot_x && gguf_is_trellis(m[0].type) && gguf_is_trellis(m[1].type) && gguf_is_trellis(m[2].type)) {
            auto tr = [](uint32_t t) -> tqllm_cuda::Trellis {
                return t == GGML_TQT ? tqllm_cuda::Trellis{8, 128, false}
                                     : tqllm_cuda::Trellis{gguf_fnt_kb(t), gguf_fnt_group(t), gguf_fnt_mix(t)};
            };
            if (tqllm_cuda::fnt_volta_prefill_pass(cp.blas(),
                    tr(m[0].type), m[0].p, static_cast<const __half *>(m[0].aux),
                    tr(m[1].type), m[1].p, static_cast<const __half *>(m[1].aux),
                    tr(m[2].type), m[2].p, static_cast<const __half *>(m[2].aux),
                    pf_xr->p, pf_ed->p, ff, h, K,
                    st.idx_host.data() + ps.at, pf_idx->p + ps.at + ps.W, ps.cap, ps.W, nullptr)) return;
        }
        // int8 per projection where the format has the kernel; the fp16 kernel otherwise (same inputs, same outputs)
        grow(pf_eg, size_t(A) * ff); grow(pf_eu, size_t(A) * ff); grow(pf_ax, size_t(A) * ff);
        const int8_t * xq = pf_int8 ? pf_xq->p : nullptr; const float * xs = pf_int8 ? pf_xs->p : nullptr; const int16_t * xsum = pf_int8 ? pf_xsum->p : nullptr;
        auto gemm_mmq_pair = [&](const Mat & mg, const Mat & mu, const void * yq, int ny, int div, __half * act, int rows, const Pass & ps) {
            if (!need_mmq || !mg.fmt || mg.fmt != mu.fmt || mg.cols != mu.cols) return false;
            const int id = mg.fmt->u4h_id();
            if (!tqllm_cuda::mmq_supports(id, mg.cols)) return false;
            if (div > 1 && tqllm_cuda::mmq_act_layout(id) != gu_layout) return false;
            const bool tiled = cp.run.tile_experts && tqllm_cuda::tiled_block_bytes(id);
            const bool gpu_auto_pass = gpu_resident_pass || gpu_staged_pass;
            return tqllm_cuda::mmq_expert_gemm_pair(id, static_cast<const uint8_t *>(mg.p), mg.aux,
                                                    static_cast<const uint8_t *>(mu.p), mu.aux, tiled, rows, mg.cols,
                                                    pf_idx->p + ps.at, gpu_auto_pass ? nullptr : (st.idx_host.data() + ps.at),
                                                    pf_idx->p + ps.at + ps.W, ps.cap, ps.W, div, yq, ny, act,
                                                    pf_tiles->p, int(pf_tiles->count), nullptr, gpu_auto_pass ? A : 0);
        };
        if (!(rot_x && m[0].fmt == m[1].fmt && m[0].fmt &&
              m[0].fmt->expert_gemm_gateup_rot(m[0], m[1], pf_xr->p, pf_ax->p, ff,
                                               pf_idx->p + ps.at, pf_idx->p + ps.at + ps.W, ps.cap, ps.W, K, nullptr)) &&
            !(!pf_int8 && !mmq_on(m[0]) && m[0].fmt == m[1].fmt && m[0].fmt &&
              m[0].fmt->expert_gemm_gateup(m[0], m[1], pf_xr->p, pf_ax->p, ff,
                                           pf_idx->p + ps.at, pf_idx->p + ps.at + ps.W, ps.cap, ps.W, K, nullptr)) &&
            !gemm_mmq_pair(m[0], m[1], pf_mq ? pf_mq->p : nullptr, n, K, pf_ax->p, ff, ps)) {
            if (!gemm_mmq(m[0], pf_mq ? pf_mq->p : nullptr, n, K, pf_eg->p, ff, ps, nullptr, nullptr, -1) && !gemm_i8(m[0], xq, xs, xsum, pf_eg->p, ff, ps, false))
                gemm_rot(m[0], pf_xr->p, pf_eg->p, ff, ps, false);
            // up on MMQ: the swiglu runs in its epilogue (pf_ax written directly, pf_eu untouched); the other paths keep the pass
            if (!gemm_mmq(m[1], pf_mq ? pf_mq->p : nullptr, n, K, pf_eu->p, ff, ps, pf_eg->p, pf_ax->p, -1)) {
                if (!gemm_i8(m[1], xq, xs, xsum, pf_eu->p, ff, ps, false)) gemm_rot(m[1], pf_xr->p, pf_eu->p, ff, ps, false);
                tqllm_cuda::fn_swiglu_bf16_h_groups(pf_eg->p, pf_eu->p, pf_ax->p, pf_idx->p + ps.at, pf_idx->p + ps.at + ps.W, ps.W, ps.cap, ff, nullptr);
            }
        }
        if (mmq_on(m[2])) {
            static_assert(sizeof(__nv_bfloat16) == 2, "pf_eg holds the down q8_1 tiles");
            require(tqllm_cuda::mmq_act_bytes(A, ff) <= size_t(A) * ff * 2, "layer-major MMQ: down tiles larger than pf_eg");
            tqllm_cuda::mmq_quantize_act_rows(pf_ax->p, A, ff, pf_idx->p + ps.at + ps.W, pf_idx->p + ps.at, ps.cap, ps.W, pf_eg->p, nullptr,
                                              tqllm_cuda::mmq_act_layout(m[2].fmt->u4h_id()));
            require(gemm_mmq(m[2], pf_eg->p, A, 1, pf_ed->p, h, ps, nullptr, nullptr, -1), "layer-major MMQ: down GEMM failed");
            return;
        }
        if (pf_int8) tqllm_cuda::k_quant_act_rows(pf_ax->p, pf_idx->p + ps.at + ps.W, pf_idx->p + ps.at, ps.cap, ps.W, 0, ff, pf_axq->p, pf_axs->p, pf_axsum->p, nullptr, pf_int8);
        if (!gemm_i8(m[2], pf_int8 ? pf_axq->p : nullptr, pf_int8 ? pf_axs->p : nullptr, pf_int8 ? pf_axsum->p : nullptr, pf_ed->p, h, ps, true)) {
            if (rot_x && m[2].fmt && m[2].fmt->has_expert_gemm_rot()) {
                __half * ax_rot = reinterpret_cast<__half *>(pf_eg->p);
                m[2].fmt->rot128_rows(pf_ax->p, ax_rot, A, ff, nullptr);
                gemm_rot(m[2], ax_rot, pf_ed->p, h, ps, true);
            } else {
                gemm(m[2], pf_ax->p, pf_ed->p, h, ps, true);
            }
        }
    };
    size_t pi = 0;
    if (!hot.empty()) { const Mat m[3] = {cache.bank_mat(layer, 0), cache.bank_mat(layer, 1), cache.bank_mat(layer, 2)}; run_pass(m, passes[pi++]); }
    size_t off[6] = {};
    if (st.K > 0) stage_offsets(lay, st.K, off);
    const int next = next_layer >= -1 ? next_layer : (layer + 1 < c.layers ? layer + 1 : -1);
    for (int g = 0; g < groups; ++g) {
        const int b = (g + st.half0) & 1; ck(cudaStreamWaitEvent(nullptr, st.ready[b], 0));
        const Pass & ps = passes[pi++];
        if (ps.cap > 0 && (gpu_staged_pass || std::any_of(st.idx_host.data() + ps.at, st.idx_host.data() + ps.at + ps.W, [](int x) { return x > 0; }))) {
            const auto & wv = st.wave[b];
            Mat m[3];
            for (int q = 0; q < 3; ++q) {
                m[q] = cache.bank_mat(layer, q);
                m[q].p = st.half[b] + (wv.compact ? wv.piece_off[q] : off[2 * q]);
                m[q].rows = (wv.compact ? ps.W : st.K) * (q == 2 ? h : ff);
                if (!wv.compact && lay.piece[2 * q + 1]) m[q].aux = st.half[b] + off[2 * q + 1];
                m[q].meta = wv.compact ? (st.half[b] + wv.meta_off[q]) : nullptr;
                m[q].slot_offsets = nullptr; m[q].slot_layouts = nullptr;
            }
            run_pass(m, ps);
        }
        ck(cudaEventRecord(st.done[b], nullptr));
        if (g + 2 < groups) { stage_upload(st, cache, layer, g + 2); st.issued = g + 3; }
    }
    // the routed experts the bank did not hold (experts read from the GGUF on demand): one more bank pass each, loaded once
    // the pass before it has run (its slots are reused); each pass's rows are its own assignments of pf_ed
    for (size_t k = 1; k < hot_passes.size(); ++k) {
        ck(cudaDeviceSynchronize());
        const int cap = cache.plan_slots(layer);
        const auto slots = cache.prepare_for_compute(layer, hot_passes[k]);
        passes.clear(); total = 0;
        {   Pass ps{cap, 1, 0, std::vector<int>(size_t(E), -1)};
            const int * ids_h = st.ids_host.data();
            int mx = 1; std::vector<int> hcnt(size_t(E), 0);
            for (int a = 0; a < A; ++a) if (ids_h[a] >= 0 && ids_h[a] < E) ++hcnt[size_t(ids_h[a])];
            for (size_t i = 0; i < hot_passes[k].size(); ++i) { ps.slot_of[size_t(hot_passes[k][i])] = slots[i]; mx = std::max(mx, hcnt[size_t(hot_passes[k][i])]); }
            ps.cap = mx; total = size_t(cap) * (1 + ps.cap); passes.push_back(std::move(ps)); }
        if (st.idx_host.size() < total) st.idx_host.reserve(std::max(total, size_t(4) << 20), "Flash-Next pass lists");
        {   std::vector<tqllm::PassSlots> ps; for (const auto & p : passes) ps.push_back({p.W, p.cap, p.at, p.slot_of.data()});
            tqllm::fill_pass_lists(st.ids_host.data(), A, E, ps, st.idx_host.data()); }
        grow(pf_idx, total);
        ck(cudaMemcpyAsync(pf_idx->p, st.idx_host.data(), total * 4, cudaMemcpyHostToDevice, nullptr));
        const Mat m[3] = {cache.bank_mat(layer, 0), cache.bank_mat(layer, 1), cache.bank_mat(layer, 2)};
        // the tile list was sized for the first pass; the device is idle here (synchronized above)
        if (const size_t nt = need_mmq ? size_t(tqllm_cuda::mmq_max_tiles(passes[0].cap, passes[0].W)) : 0; pf_tiles && pf_tiles->count < nt)
            pf_tiles = std::make_unique<Device<int2>>(nt);
        run_pass(m, passes[0]);
    }
    if (temp_bank) { ck(cudaDeviceSynchronize()); cache.release_bank(layer); }
    lmark(2);
    // queue the next layer's first groups now: they land while this layer finishes and the next one's dense part runs
    if (pf_hold_next) {}  // step_outer: the next chunk of this layer reads the same staged experts
    else if (next >= 0 && stage_k > 0 && st.copy && stage_early(next) && (!cache.bank_ready(next) || cache.slots(next) < E))
        stage_begin(st, cache, next);
    else { st.layer = -1; st.cache = nullptr; st.plan.clear(); st.issued = 0; }
    // combine and the hyper-connection update per sub-chunk (rows of `wide` replaced)
    // --ablate: the FFN output loses coef[t] * dir in the combine (fn_ablate.hpp; coef from the same FFN rows)
    const auto & ab = tqllm::flashnext::ablation();
    const float * adir = ab.ffn(layer) ? ab.dir(layer) : nullptr;
    for (int d = 0; d < n; d += sub_bal) {
        const int nd = std::min(sub_bal, n - d); ArenaMark scratch;
        std::unique_ptr<Device<float>> coef;
        if (adir) {
            coef = std::make_unique<Device<float>>(size_t(nd));
            tqllm_cuda::fn_ablate_moe_coef(pf_ed->p + size_t(d) * K * h, pf_weights->p + size_t(d) * K, pf_sd->p + size_t(d) * h, pf_sw->p + d,
                                           adir, ab.wf[size_t(layer)], coef->p, h, K, nd, nullptr);
        }
        if (wide_b) tqllm_cuda::fn_moe_hc_combine(pf_ed->p + size_t(d) * K * h, pf_weights->p + size_t(d) * K, pf_sd->p + size_t(d) * h, pf_sw->p + d,
                                                  pf_inject->p + size_t(d) * c.hc, wide_b + size_t(d) * width, h, K, c.hc, nd, nullptr,
                                                  adir, coef ? coef->p : nullptr);
        else tqllm_cuda::fn_moe_hc_combine(pf_ed->p + size_t(d) * K * h, pf_weights->p + size_t(d) * K, pf_sd->p + size_t(d) * h, pf_sw->p + d,
                                           pf_inject->p + size_t(d) * c.hc, wide + size_t(d) * width, h, K, c.hc, nd, nullptr,
                                           adir, coef ? coef->p : nullptr);
        if (ab.stream(layer)) {  // --ablate stream weight over every stream of these rows
            if (wide_b) tqllm_cuda::fn_ablate_rows(wide_b + size_t(d) * width, ab.sdir(layer), ab.ws[size_t(layer)], h, nd * c.hc, nullptr, ab.sdir_count());
            else tqllm_cuda::fn_ablate_rows(wide + size_t(d) * width, ab.sdir(layer), ab.ws[size_t(layer)], h, nd * c.hc, nullptr, ab.sdir_count());
        }
    }
    if (kPrefillLog) { lmark(3); if (lt[3] > 0)
        std::fprintf(stderr, "tqllm: prefill layer %d n %d %.0f ms: dense %.0f, routing + plan %.0f, experts %.0f, combine %.0f\n",
                     layer, n, lt[3], lt[0], lt[1] - lt[0], lt[2] - lt[1], lt[3] - lt[2]); }
}
