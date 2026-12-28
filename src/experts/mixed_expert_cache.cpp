#include "mixed_expert_cache_state.hpp"
#include <cmath>

namespace tqllm {
void dump_expert_links(const char * why) {
    static std::atomic<bool> dumped{false};
    if (dumped.exchange(true)) return;
    std::lock_guard<std::mutex> lock(link_traces_mu());
    for (const TQTrace * t : link_traces()) if (t->noted()) t->dump(stderr, why);
}
// guess copies on the link at once: a demand batch waits behind at most this many (expert_prediction.hpp holds the
// measurement); experts per staged prefetch batch: the staging buffer is reused in copy-stream order
MixedExpertCache::MixedExpertCache(int l, int e, int h, int f, int c, size_t b, Source s, cudaStream_t st)
    : state_(std::make_unique<State>(l, e, h, f, c, b, std::move(s), st)) {}
MixedExpertCache::~MixedExpertCache() = default;
void MixedExpertCache::set_compact_host_blocks(bool enabled) {
    state_->compact_host_layers.clear();
    state_->compact_host_blocks = enabled;
}
void MixedExpertCache::set_compact_host_blocks(int layer, bool enabled) {
    auto & s = *state_;
    if (layer < 0 || layer >= s.layers) throw std::out_of_range("mixed cache: layer out of range");
    if (s.compact_host_layers.size() != size_t(s.layers)) s.compact_host_layers.assign(size_t(s.layers), int8_t(-1));
    s.compact_host_layers[size_t(layer)] = int8_t(enabled ? 1 : 0);
}
std::vector<int> MixedExpertCache::prepare(int layer, const std::vector<int> & ids, int temporary_slots) { return prepare_impl(layer, ids, temporary_slots, false, false, true, 1, false); }
std::vector<int> MixedExpertCache::prepare_verify(int layer, const std::vector<int> & ids, int n_tokens, bool defer_heat) { return prepare_impl(layer, ids, 0, false, false, true, std::max(1, n_tokens), defer_heat); }
std::vector<int> MixedExpertCache::prepare_prefill_lot(int layer, const std::vector<int> & ids, int temporary_slots, bool protect_scan, size_t hot_stream_cap) { return prepare_impl(layer, ids, temporary_slots, true, protect_scan, true, 1, false, hot_stream_cap); }
std::vector<int> MixedExpertCache::prepare_impl(int layer, const std::vector<int> & ids, int temporary_slots, bool prefill_lot, bool protect_scan, bool demand_accounting, int verify_tokens, bool defer_heat, size_t hot_stream_cap) {
    auto & s = *state_;
    if (s.tier && !s.tier_prefetch && !s.miss_stream)
        throw std::logic_error("mixed cache: demand-only host tier requires a bound miss stream");
    if (layer < 0 || layer >= s.layers || ids.empty()) throw std::invalid_argument("mixed cache: invalid layer or empty assignments");
    if (temporary_slots < 0 || temporary_slots > s.experts) throw std::invalid_argument("mixed cache: invalid temporary bank capacity");
    if (demand_accounting) {
        if (!s.layer_calls.empty()) ++s.layer_calls[size_t(layer)];
        // Prefill windows advance layer_uses once in begin_prefill_window() rather than once per lot,
        // preventing multi-lot tool turns (e.g. 49 lots) from decaying decode heat by 0.9^49.
        if (!prefill_lot) ++s.layer_uses[size_t(layer)];
    }
    // flat bookkeeping (no set / map per call): generation stamp = membership, where[] = slot of a needed expert
    if (++s.gen == 0) { std::fill(s.mark.begin(), s.mark.end(), 0u); s.gen = 1; }
    std::vector<int> needed; needed.reserve(ids.size());
    for (int id : ids) {
        if (id < 0 || id >= s.experts) throw std::invalid_argument("mixed cache: expert out of range: layer=" + std::to_string(layer) + " id=" + std::to_string(id) + " experts=" + std::to_string(s.experts) + " n=" + std::to_string(ids.size()));
        if (s.mark[id] != s.gen) { s.mark[id] = s.gen; s.where[id] = -1; needed.push_back(id); }
    }
    std::sort(needed.begin(), needed.end());  // same order as the former std::set: same slot assignment
    auto is_needed = [&](int e) { return e >= 0 && s.mark[e] == s.gen; };
    const auto it = s.banks.find(layer);
    State::Bank * bank = it == s.banks.end() ? nullptr : it->second.get();
    if (!bank && !temporary_slots && !(layer < int(s.planned.size()) && s.planned[size_t(layer)])) s.choose_cap(layer);
    if (layer < int(s.planned.size())) s.planned[size_t(layer)] = 0;
    const int capacity = bank ? bank->cap : (temporary_slots ? temporary_slots : s.cap_of(layer));
    if (needed.size() > size_t(capacity)) throw std::invalid_argument("mixed cache: active set exceeds slots");
    if (prefill_lot) s.has_prefill_lots = true;
    if (s.miss_pending) s.wait_misses_impl();
    if (bank && s.drip_slots && !s.drip_marked.empty()) {
        bool reads = false;
        for (int j = 0; j < bank->cap && !reads; ++j) reads = bank->dripping[size_t(j)] && is_needed(bank->ids[size_t(j)]);
        if (reads) s.drip_join();
    }
    if (bank && bank->pending) {
        ++s.counters.pf_pending;
        const bool running = bank->ready && cudaEventQuery(bank->ready) == cudaErrorNotReady;
        if (running) ++s.counters.pf_running;
        if (running) {  // the bank-wide wait below also covers copies of experts this call does not read
            for (int j = 0; j < bank->cap; ++j) if (bank->inflight[j] && !is_needed(bank->ids[j])) { ++s.counters.pf_waited_unread; break; }
        }
    }
    if (bank && bank->pending) {
        checked(cudaStreamWaitEvent(s.stream, bank->ready, 0));
        if (s.stream != cudaStreamPerThread) checked(cudaStreamWaitEvent(cudaStreamPerThread, bank->ready, 0));
        if (s.miss_stream) checked(cudaStreamWaitEvent(s.miss_stream, bank->ready, 0));
        if (s.own_miss && s.own_miss != s.miss_stream) checked(cudaStreamWaitEvent(s.own_miss, bank->ready, 0));
        checked(s.raw_repack.wait_event(bank->ready));
        bank->pending = false; std::fill(bank->inflight.begin(), bank->inflight.end(), 0);
    }
    if (bank) for (int j = 0; j < bank->cap; ++j) if (is_needed(bank->ids[j])) {
        s.where[bank->ids[j]] = j;
        if (bank->speculative[j]) { ++s.prefetch_used; bank->speculative[j] = 0; }
    }
    if (bank) for (int id : s.unseat(layer, *bank, needed)) s.where[id] = -1;
    struct Incoming {
        int id = -1;
        std::array<ExpertPayload, 3> payload{};
        const char * prepacked = nullptr;
    };
    std::vector<Incoming> incoming;
    std::vector<int> missing;
    for(int id:needed)if(s.where[id]<0)missing.push_back(id);
    // An interleaved pure-hit prefill lot on the active layer keeps prior cold-lot release events and unions in_use
    // so the next cold lot's DMA overlaps both the prior cold lot's MMQ and this resident sub-lot's MMQ.
    const bool same_layer_hit = prefill_lot && s.active == layer && missing.empty();
    if (s.miss_stream && s.active >= 0 && !same_layer_hit) {
        auto & prev = *s.banks.at(s.active);
        if (s.has_prefill_lots && prev.used) { std::swap(prev.released, prev.prev_released); prev.prev_used = true; }
        if (!prev.released) checked(cudaEventCreateWithFlags(&prev.released, cudaEventDisableTiming));
        checked(cudaEventRecord(prev.released, s.stream)); prev.used = true;
    }
    struct UnpinTier { HostExpertTier * t; ~UnpinTier() { if (t) t->unpin_all(); } } unpin_tier{s.tier};
    const bool stream_payloads = !s.tier && s.async_batch_source && bank && !missing.empty();
    std::vector<std::shared_future<std::array<ExpertPayload,3>>> pending;
    if (s.tier) {
        for (int id : missing) incoming.emplace_back(id, std::array<ExpertPayload, 3>{});
        // A bank needs one raw descriptor to discover its row layout. Existing banks need only tier addresses.
        if (!bank) {
            auto & sample = incoming.front().payload;
            sample = s.source(layer, missing.front());
            for (int p = 0; p < 3; ++p) s.validate(sample[p], layer, p);
        }
    } else if (stream_payloads) {
        if (!s.staged_misses || s.prepacked) throw std::invalid_argument("mixed cache: async source requires row-layout staged misses");
        pending = s.async_batch_source(layer, missing);
        if (pending.size() != missing.size()) throw std::invalid_argument("mixed cache: async source count mismatch");
        for (auto & future : pending) if (!future.valid()) throw std::invalid_argument("mixed cache: invalid async source future");
        for (int id : missing) incoming.push_back({id, {}, nullptr});
    } else if(s.batch_source && !missing.empty()) {
        auto payloads=s.batch_source(layer,missing);
        if(payloads.size()!=missing.size())throw std::invalid_argument("mixed cache: batch source count mismatch");
        for(size_t i=0;i<missing.size();++i) {
            for(int p=0;p<3;++p)s.validate(payloads[i][p],layer,p,bank);
            const char * pp = s.prepacked ? s.prepacked(layer, missing[i]) : nullptr;
            incoming.push_back({missing[i], std::move(payloads[i]), pp});
        }
    } else for(size_t i=0;i<missing.size();++i) {
        const int id=missing[i];
        const char * pp = s.prepacked ? s.prepacked(layer, id) : nullptr;
        if ((bank || i > 0) && pp != nullptr && !s.staged_misses) {
            incoming.push_back({id, {}, pp});
            continue;
        }
        auto payload=s.source(layer,id);
        for(int p=0;p<3;++p)s.validate(payload[p],layer,p,bank);
        incoming.push_back({id, std::move(payload), pp});
    }
    const int layer_ff = s.ff_of(layer);
    if (!bank) {
        const auto & first = incoming.front().payload;
        if (!s.tier) for (const auto & item : incoming) {
            const auto & payload = item.payload;
            if (!payload[1].bytes.data) continue;
            for (int p = 0; p < 3; ++p) {
                if (p == 0 && !first[0].bytes.data && !payload[0].bytes.data) continue;
                if (payload[p].type != first[p].type ||
                    (!first[p].bytes.data) != (!payload[p].bytes.data))
                    throw std::invalid_argument("mixed cache: types vary within a layer projection");
                size_t slot = 0;
                if (first[p].bytes.size != payload[p].bytes.size &&
                    expert_weight_format(first[p].type)->expert_slot_layout(first[p].type, p == 2 ? s.hidden : layer_ff,
                        p == 2 ? layer_ff : s.hidden, first[p].bytes.size, slot))
                    throw std::invalid_argument("mixed cache: slot size varies within a layer projection");
            }
        }
        s.active = -1;
        auto created = s.create(layer, first, capacity); bank = created.get(); bank->temporary = (temporary_slots > 0); s.banks.emplace(layer, std::move(created)); ++s.counters.bank_builds;
        if (s.prepacked && s.registered && (!s.tier || s.tier_prefetch)) s.grow_pf(kPfBatch * State::expert_bytes(*bank));
    }
    const bool scan_bypass = s.tier != nullptr && s.tier_scan_bypass && prefill_lot && protect_scan && !s.staged_misses;
    const bool hot_stream_bypass = s.tier != nullptr && (s.tier_decode_exclusive || s.tier_scan_bypass) && prefill_lot && !protect_scan && !s.staged_misses;
    bool tier_streamed_staging = false;
    if (s.tier) {
        s.tier_epoch();
        if (!missing.empty()) {
            const size_t exp_b = State::expert_bytes(*bank);
            if (s.tier->layer_bytes(layer) != exp_b ||
                (!s.tier->layer_has_compact_blocks(layer) && s.tier->block_bytes(layer) < exp_b))
                throw std::invalid_argument("mixed cache: host tier differs from bank row layout");
            if (scan_bypass || hot_stream_bypass) {
                // Scan-resistant prefill lot:
                // - Cold lot (scan_bypass): serve HostTier hits, admit misses only into free (or released VRAM-duplicate)
                //   blocks, and stream remaining cold misses through double-buffered pinned staging via read_into().
                // - Hot lot going to VRAM under scan_bypass/decode_exclusive: serve HostTier hits (released after H2D),
                //   and stream moderate missing sets (<= hot_stream_cap experts) through staging so VRAM-bound experts
                //   never evict warm non-VRAM HostTier residents. For borrowed layers (`temporary_slots > 0`), apply the
                //   window's admission mask so `tail_hot` experts land in HostTier before `~TempBank()` drops VRAM.
                const size_t hot_lim = hot_stream_cap > 0 ? hot_stream_cap : kMaxHotStream;
                size_t hot_not_in_tier = 0;
                if (hot_stream_bypass) {
                    for (const auto & item : incoming)
                        if (s.tier->peek(layer, item.id) < 0) ++hot_not_in_tier;
                }
                const bool use_hot_stream = hot_stream_bypass && hot_not_in_tier > 0 && hot_not_in_tier <= hot_lim;
                if (scan_bypass || use_hot_stream) {
                    const bool use_admit = scan_bypass || (use_hot_stream && temporary_slots > 0);
                    const std::vector<uint8_t> * admit_mask =
                        (use_admit && size_t(layer) < s.prefill_admit_mask.size() &&
                         !s.prefill_admit_mask[size_t(layer)].empty())
                            ? &s.prefill_admit_mask[size_t(layer)]
                            : nullptr;
                    int zero_budget = 0;
                    int & ev_budget = (use_admit && size_t(layer) < s.prefill_admit_rem.size())
                                          ? s.prefill_admit_rem[size_t(layer)]
                                          : zero_budget;
                    std::vector<const char *> lot_ptrs;
                    auto ensure_staging = [&](size_t n_staged) -> char * {
                        s.swap_staging();
                        if (s.staging_ready) checked(cudaEventSynchronize(s.staging_ready));
                        const size_t need_b = n_staged * exp_b;
                        if (need_b > s.staging_bytes) {
                            if (s.staging) cudaFreeHost(s.staging);
                            s.staging = nullptr; s.staging_bytes = 0;
                            checked(pin_host(reinterpret_cast<void **>(&s.staging), need_b));
                            s.staging_bytes = need_b;
                        }
                        return s.staging;
                    };
                    tier_streamed_staging = s.tier->prepare_scan_lot(
                        layer, missing, admit_mask, /*allow_free_without_mask=*/use_admit,
                        ev_budget, ensure_staging, lot_ptrs);
                    for (size_t i = 0; i < incoming.size(); ++i) incoming[i].prepacked = lot_ptrs[i];
                } else {
                    s.tier->ensure(layer, missing, s.tier_fence);
                    for (auto & item : incoming) item.prepacked = s.tier->peek_ptr(layer, item.id);
                }
            } else {
                s.tier->ensure(layer, missing, s.tier_fence);
                for (auto & item : incoming) item.prepacked = s.tier->peek_ptr(layer, item.id);
            }
        } else {
            s.tier->mark_layer_seen(layer);
        }
    }
    for (const auto & item : incoming) s.validate_prepacked(*bank, item.prepacked);
    if (demand_accounting) s.active = -1;
    bool all_loader = !s.tier && !stream_payloads && !s.staged_misses && !incoming.empty();
    if (all_loader && s.prepacked) for (const auto & item : incoming) if (item.prepacked) { all_loader = false; break; }
    // The types of each projection were checked against the bank or the first incoming expert.
    const auto & types = bank->types;
    bool all_load_into = all_loader;
    for (int p = 0; p < 3 && all_load_into; ++p) {
        if (!bank->stride[p]) continue;
        all_load_into = expert_weight_format(types[size_t(p)])->has_load_into();
    }
    constexpr size_t kLoaderLot = 8;
    constexpr size_t kGpuRepackMin = 5;
    const bool pipeline_eligible = s.pipeline_loader_misses && all_load_into && s.miss_stream && !incoming.empty() &&
                                   !s.prepacked && !s.batch_source && !s.async_batch_source && s.start_repack_pool();
    bool gpu_repack = pipeline_eligible && bank->stride[0] != 0 && incoming.size() >= kGpuRepackMin &&
                      s.hidden > 0 && layer_ff > 0 && (s.hidden % 256) == 0 && (layer_ff % 256) == 0;
    std::array<int, 3> gpu_repack_kind{}, gpu_repack_blocks{};
    std::array<size_t, 3> gpu_raw_off{}, gpu_raw_bytes{};
    size_t gpu_raw_slot_bytes = 0;
    if (gpu_repack) {
        for (int p = 0; p < 3 && gpu_repack; ++p) {
            const int kind = expert_weight_format(types[size_t(p)])->gpu_repack_kind();
            const int rows = p == 2 ? s.hidden : layer_ff, cols = p == 2 ? layer_ff : s.hidden;
            if (!bank->matrices[p].p || !bank->matrices[p].aux ||
                !tqllm_cuda::udq_gpu_repack_plane_sizes(kind, rows, cols, bank->stride[p], bank->aux_stride[p],
                                                        gpu_repack_blocks[size_t(p)], gpu_raw_bytes[size_t(p)])) {
                gpu_repack = false;
            } else {
                gpu_repack_kind[size_t(p)] = kind;
                gpu_raw_off[size_t(p)] = gpu_raw_slot_bytes;
                gpu_raw_slot_bytes += gpu_raw_bytes[size_t(p)];
            }
        }
        for (size_t i = 0; i < incoming.size() && gpu_repack; ++i)
            for (int p = 0; p < 3 && gpu_repack; ++p)
                if (incoming[i].payload[p].type != types[size_t(p)] || !incoming[i].payload[p].bytes.data ||
                    incoming[i].payload[p].bytes.size != gpu_raw_bytes[size_t(p)])
                    gpu_repack = false;
        if (gpu_repack) {
            cudaError_t sync_err = cudaSuccess;
            gpu_repack = s.raw_repack.ensure(gpu_raw_slot_bytes, s.miss_stream, sync_err);
            checked(sync_err);
        }
    }
    const bool pipeline = pipeline_eligible && !gpu_repack && incoming.size() > kLoaderLot;
    const bool early_dma = pipeline_eligible && !gpu_repack && incoming.size() <= kLoaderLot;
    if ((s.staged_misses || (all_loader && !gpu_repack)) && !incoming.empty()) {
        if (s.staged_misses && !stream_payloads) for (const auto & item : incoming) for (int p=0;p<3;++p)
            if (bank->stride[p] && (!item.payload[p].row_layout || bank->aux_stride[p] || item.payload[p].bytes.size != bank->stride[p]))
                throw std::invalid_argument("mixed cache: staged misses require bank-layout data without aux");
        s.swap_staging();
        if (s.staging_ready) checked(cudaEventSynchronize(s.staging_ready));
    }
    const bool split = split_bank_layout_misses() || (this->split() && all_loader);
    size_t staging_experts = pipeline ? kLoaderLot : 0;
    if (!s.tier && !pipeline && !gpu_repack) for (const auto & item : incoming) {
        const bool direct_reg = !stream_payloads && s.prepacked && s.registered && split && !host_coherent() &&
                                item.prepacked != nullptr;
        if (!direct_reg) ++staging_experts;
    }
    const size_t need = staging_experts * State::expert_bytes(*bank);
    if (need > s.staging_bytes) {
        if (!pipeline && !early_dma) {
            checked(cudaStreamSynchronize(s.stream)); if (s.miss_stream) checked(cudaStreamSynchronize(s.miss_stream));
        }
        if (s.staging) cudaFreeHost(s.staging);
        s.staging = nullptr; s.staging_bytes = 0;
        checked(pin_host(reinterpret_cast<void **>(&s.staging), need)); s.staging_bytes = need;
        if (tqllm::debug_on("mem")) std::fprintf(stderr, "STAGING grow layer %d: %zu experts, %.1f MB pinned%s\n", layer, staging_experts, need / 1048576.0, (s.prepacked && !s.registered) ? " + device" : "");
    }
    if (pipeline && need > s.staging_alt_bytes) {
        if (s.staging_alt_ready) checked(cudaEventSynchronize(s.staging_alt_ready));
        if (s.staging_alt) cudaFreeHost(s.staging_alt);
        s.staging_alt = nullptr; s.staging_alt_bytes = 0;
        checked(pin_host(reinterpret_cast<void **>(&s.staging_alt), need)); s.staging_alt_bytes = need;
        if (tqllm::debug_on("mem")) std::fprintf(stderr, "STAGING alt grow layer %d: %zu experts, %.1f MB pinned\n", layer, staging_experts, need / 1048576.0);
    }
    // device staging serves only an unregistered prepacked pack (one upload + scatter); tracked independently of the
    // double-buffered host staging so swapping staging <-> staging_alt cannot shrink device_staging below need.
    if (s.prepacked && !s.registered && need > s.device_staging_bytes) {
        checked(cudaStreamSynchronize(s.stream)); if (s.miss_stream) checked(cudaStreamSynchronize(s.miss_stream));
        if (s.device_staging) { cudaFree(s.device_staging); s.device_staging = nullptr; s.device_staging_bytes = 0; }
        checked(cudaMalloc(reinterpret_cast<void **>(&s.device_staging), need)); s.device_staging_bytes = need;
    }
    std::vector<tqllm_cuda::ScatterItem> scatter, direct;
    // Host staging is rewritten below; registered prepacked misses never touch it (stream order guards device_staging).
    bool host_idle = false;
    auto idle_host = [&] {
        if (!host_idle) {
            if (s.staging_ready) checked(cudaEventSynchronize(s.staging_ready));
            if (!s.staged_misses) {
                checked(cudaStreamSynchronize(s.stream));
                if (s.miss_stream) checked(cudaStreamSynchronize(s.miss_stream));
            }
            host_idle = true;
        }
    };
    // Split mode: misses upload on the miss stream once the compute stream has released this bank.
    // On GPU repack, H2D lands in private raw_dev[0..1], so only raw_split_stream waits on bank release.
    cudaStream_t up = split ? s.miss_stream : s.stream;
    const bool disjoint_overlap = prefill_lot && split && !incoming.empty() && bank->used && (!s.prepacked || s.tier);
    bool waited_cur_release = !disjoint_overlap;
    if (gpu_repack) {
        if (disjoint_overlap) { if (bank->prev_used) checked(s.raw_repack.wait_event(bank->prev_released)); }
        else if (bank->used) checked(s.raw_repack.wait_event(bank->released));
        if (bank->ready) checked(s.raw_repack.wait_event(bank->ready));
    } else if (split && !incoming.empty()) {
        if (disjoint_overlap) { if (bank->prev_used) checked(cudaStreamWaitEvent(up, bank->prev_released, 0)); }
        else if (bank->used) checked(cudaStreamWaitEvent(up, bank->released, 0));
        if (bank->ready) checked(cudaStreamWaitEvent(up, bank->ready, 0));  // a victim may be an in-flight prefetch
    }
    bool dma_issued = false, used_staging_up = false, used_staging_stream = false;
    size_t offset = 0;
    size_t read_at = 0;
    std::vector<void *> batch_dst; std::vector<const void *> batch_src; std::vector<size_t> batch_bytes;
    std::vector<void *> back_dst; std::vector<const void *> back_src; std::vector<size_t> back_bytes;  // evicted experts back to the host tier
    std::vector<State::DownTransJob> back_col_down;
    std::vector<State::DownTransJob> h2d_col_down;
    const bool col_down_tier = s.tier != nullptr && s.layer_down_col_major(*bank);
    if (col_down_tier && (!s.registered || s.tier_prefetch))
        throw std::logic_error("mixed cache: down_col_major requires registered demand-only host tier");
    const size_t down_po = col_down_tier ? bank_down_plane_offset(*bank) : 0u;
    std::vector<int> demoted;
    if (s.tier) demoted.reserve(incoming.size());
    const bool tier_copy_back = s.tier_copies_back() && !scan_bypass && !temporary_slots && !bank->temporary;
    // Under scan_bypass-guarded prefill (`s.tier_scan_bypass && prefill_lot`), never D2H-demote transient
    // scan-overflow victims (`bank->scan_transient != 0`) into HostTier, and never demote while unseen layers
    // still hold startup reservations; genuine VRAM-exclusive residents (`scan_transient == 0`) displaced on
    // warm passes ARE D2H-demoted back to HostTier so disjoint L1+L2 capacity never leaks to NVMe.
    const bool tier_do_demote = (tier_copy_back && !(s.tier_scan_bypass && prefill_lot)) ||
        (s.tier != nullptr && s.tier_decode_exclusive && !prefill_lot && !temporary_slots && !bank->temporary);
    const bool tier_warm_scan_demote =
        s.tier != nullptr && s.tier_copies_back() && s.tier_scan_bypass && prefill_lot &&
        !temporary_slots && !bank->temporary &&
        s.tier->unseen_other_layers(layer) == 0;
    // Under scan_bypass or temporary_slots, experts loaded into VRAM scan/temp slots are transient and will be
    // overwritten without D2H copy-back: never release their warm HostTier copies.
    // On hot prefill lots under tier_scan_bypass (even when decode stays inclusive with zero D2H demotes), release
    // VRAM-resident HostTier copies so subsequent cold lots reclaim those duplicate blocks for disjoint L1+L2 coverage.
    const bool tier_do_release = tier_copy_back ||
        (s.tier != nullptr && (s.tier_decode_exclusive || (s.tier_scan_bypass && prefill_lot)) &&
         !scan_bypass && !temporary_slots && !bank->temporary);
    if (s.tier && tier_do_release) {
        for (int id : needed) {
            const int sl = s.where[id];
            if (sl >= 0 && bank->scan_transient[size_t(sl)]) {
                s.tier->release(layer, id);
                bank->scan_transient[size_t(sl)] = 0;
            }
        }
    }
    // (id, target) of every miss queued into the batch below: bank->ids / s.where are committed immediately, as for every
    // other miss path (victim selection within this call relies on bank->ids[target] reading as occupied right away, and
    // MixedExpertCache::resident() scans bank->ids directly - deferring the commit until the copy succeeds let two misses
    // in the same call double-book a slot, caught by test-mixed-expert-cache). If the batch fails, every (id, target) here
    // is rolled back to -1 in the catch block below (10-29 review: without the rollback, a failed copy left the slot
    // reading as a permanent hit on stale bytes - the slot is never re-copied once it reads resident).
    // misses whose copy is deferred past the loop (batched DMA, zero-copy kernel reads, staged scatter): a later miss of the
    // same call that throws must take their residency back, or they read as hits on bytes never copied (GB10 takes the
    // zero-copy path, the 3090 the batched one)
    std::vector<std::pair<int, int>> batch_commit;
    std::vector<tqllm_cuda::ScatterItem> picked;  // parked experts: device-to-device into their slots, on the link stream
    auto flush_batch = [&] {
        const bool overlap = split && up != nullptr;
        if (!back_dst.empty()) {  // device to host first: the copies below overwrite those slots (same stream)
            checked(tqllm_cuda::memcpy_batch_async(back_dst.data(), back_src.data(), back_bytes.data(), back_dst.size(), up, overlap));
            back_dst.clear(); back_src.clear(); back_bytes.clear();
        }
        if (!back_col_down.empty()) {
            s.d2h_col_down_batch(layer, back_col_down, up);
            back_col_down.clear();
        }
        if (!batch_dst.empty()) {
            if (s.park) { s.reap(); s.counters.demand_behind_max = std::max<uint64_t>(s.counters.demand_behind_max, s.flights.size()); }
            checked(tqllm_cuda::memcpy_batch_async(batch_dst.data(), batch_src.data(), batch_bytes.data(), batch_dst.size(), up, overlap));
            batch_dst.clear(); batch_src.clear(); batch_bytes.clear();
        }
        if (!h2d_col_down.empty()) {
            s.h2d_col_down_batch(layer, h2d_col_down, up);
            h2d_col_down.clear();
        }
    };
    // Misses that need the loader (a format conversion) are converted on the persistent worker pool first, each
    // (expert, projection) straight into its disjoint slice of the pinned staging buffer via zero-alloc load_into()
    // when available (no per-wave thread spawn, no intermediate std::vector mmap/munmap page faults, no nested threads).
    struct Repacked { std::array<const void *, 3> p{}, aux{}; };
    std::vector<Repacked> repacked;
    size_t per_expert = 0;
    std::array<size_t, 3> proj_off{};
    if (all_loader) for (int p = 0; p < 3; ++p) { proj_off[size_t(p)] = per_expert; per_expert += bank->stride[p] + bank->aux_stride[p]; }
    auto read_expert_slice = [](const ExpertPayload & pl, size_t sub_off, size_t sub_len) -> const char * {
        if (pl.direct_file && pl.direct_file->ok() && sub_len > 0 && sub_off <= pl.bytes.size &&
            sub_len <= pl.bytes.size - sub_off) {
            thread_local std::vector<char> direct_buf;
            if (direct_buf.size() < sub_len) direct_buf.resize(sub_len);
            if (pl.direct_file->read_direct_at(direct_buf.data(), sub_len, pl.direct_offset + sub_off) ==
                int64_t(sub_len)) {
                return direct_buf.data();
            }
        }
        return pl.bytes.data + sub_off;
    };
    auto repack = [&](size_t first, size_t count, size_t stage_base = 0) {
        auto repack_one = [&](size_t k, int p) {
            const size_t stride = bank->stride[p], aux_stride = bank->aux_stride[p];
            if (!stride) { repacked[k].p[size_t(p)] = nullptr; repacked[k].aux[size_t(p)] = nullptr; return; }
            const int cols = p == 2 ? layer_ff : s.hidden, rows = p == 2 ? s.hidden : layer_ff;
            char * dst_p = s.staging + (stage_base + k) * per_expert + proj_off[size_t(p)];
            char * dst_aux = aux_stride ? (dst_p + stride) : nullptr;
            const auto & payload = incoming[first + k].payload[p];
            const char * raw_ptr = read_expert_slice(payload, 0, payload.bytes.size);
            const WeightFormat * wf = expert_weight_format(payload.type);
            Mat m{};
            if (!wf->load_into(raw_ptr, payload.bytes.size, rows, cols, dst_p, stride, dst_aux, aux_stride, m)) {
                if (all_load_into) throw std::logic_error("mixed cache: load_into refused matching bank layout");
                size_t at = (stage_base + k) * per_expert + proj_off[size_t(p)];
                const size_t end = at + stride + aux_stride;
                Upload stage = [&](const void * data, size_t bytes) {
                    if (at + bytes > end) throw std::invalid_argument("mixed cache: repacked expert larger than its slot");
                    std::memcpy(s.staging + at, data, bytes); const void * where = s.staging + at; at += bytes; return where;
                };
                m = wf->load(std::vector<char>(raw_ptr, raw_ptr + payload.bytes.size), rows, cols, stage, nullptr);
            }
            if (m.fmt != bank->matrices[p].fmt || m.type != bank->matrices[p].type)
                throw std::invalid_argument("mixed cache: per-expert runtime format changed");
            State::tile_buf_if(s.tiled_experts, m.fmt, const_cast<char *>(static_cast<const char *>(m.p)), stride, rows, cols);
            repacked[k].p[size_t(p)] = m.p; repacked[k].aux[size_t(p)] = m.aux;
        };
        if (auto * pool = all_load_into ? s.start_repack_pool() : nullptr) {
            pool->run(int(count * 3), [&](int task) { repack_one(size_t(task) / 3, task % 3); });
        } else {
            // Formats without load_into() may fan out inside load(); run serially here to avoid nested thread pools.
            for (size_t k = 0; k < count; ++k)
                for (int p = 0; p < 3; ++p) repack_one(k, p);
        }
    };
    bool half_first = early_dma && !bank->sized;
    if (half_first) {
        for (int p = 0; p < 3; ++p) {
            if (!bank->stride[p]) continue;
            const int rows = p == 2 ? s.hidden : layer_ff;
            const auto & payload = incoming[0].payload[p];
            if (!expert_weight_format(payload.type)->has_row_split_load_into() ||
                rows < 2 || (rows % 2) != 0 || (s.tiled_experts && (rows % 32) != 0) ||
                (payload.bytes.size % 2) != 0 ||
                (bank->stride[p] % 2) != 0 ||
                (bank->aux_stride[p] % 2) != 0) {
                half_first = false;
                break;
            }
        }
    }
    auto repack_half = [&](size_t idx, int part) {
        auto * pool = s.start_repack_pool();
        if (!pool) throw std::logic_error("mixed cache: repack pool unavailable");
        pool->run(3, [&](int p) {
            if (!bank->stride[p]) { repacked[0].p[size_t(p)] = nullptr; repacked[0].aux[size_t(p)] = nullptr; return; }
            const int cols = p == 2 ? layer_ff : s.hidden, rows = (p == 2 ? s.hidden : layer_ff) / 2;
            const size_t half_w = bank->stride[p] / 2, half_aux = bank->aux_stride[p] / 2;
            char * dst_p = s.staging + idx * per_expert + proj_off[size_t(p)] + size_t(part) * half_w;
            char * dst_aux = half_aux
                ? (s.staging + idx * per_expert + proj_off[size_t(p)] + bank->stride[p] + size_t(part) * half_aux)
                : nullptr;
            const auto & payload = incoming[idx].payload[p];
            const size_t half_raw = payload.bytes.size / 2;
            const char * raw_ptr = read_expert_slice(payload, size_t(part) * half_raw, half_raw);
            const WeightFormat * wf = expert_weight_format(payload.type);
            Mat m{};
            if (!wf->load_into(raw_ptr, half_raw, rows, cols,
                               dst_p, half_w, dst_aux, half_aux, m))
                throw std::logic_error("mixed cache: load_into refused matching bank layout");
            if (m.fmt != bank->matrices[p].fmt || m.type != bank->matrices[p].type || m.p != dst_p || m.aux != dst_aux)
                throw std::invalid_argument("mixed cache: per-expert runtime format changed");
            State::tile_buf_if(s.tiled_experts, m.fmt, dst_p, half_w, rows, cols);
            repacked[0].p[size_t(p)] = m.p; repacked[0].aux[size_t(p)] = m.aux;
        });
    };
    if (all_loader && !gpu_repack) {
        host_idle = true;  // staging_ready for this swapped staging buffer was synchronized above
        repacked.resize(pipeline ? kLoaderLot : early_dma ? 1 : incoming.size());
        if (!pipeline && !early_dma) repack(0, incoming.size());
    }
    const bool defer_verify_heat = defer_heat && !prefill_lot && !temporary_slots;
    const bool use_adaptive = demand_accounting && s.adaptive_heat;
    const bool restore_policy_on_err = use_adaptive && !temporary_slots && !prefill_lot && !defer_verify_heat && !incoming.empty();
    std::vector<uint8_t> protected_slots; bool use_prob_lru = false; ExpertHeatPolicy::LayerSnapshot policy_snap;
    if (use_adaptive && !temporary_slots && !incoming.empty()) {
        if (prefill_lot) {
            if (protect_scan) s.policy.mark_top_slots(layer, bank->ids, bank->ages, std::max(0, bank->cap - ExpertHeatPolicy::scan_slots_for(bank->cap)), protected_slots);
        } else if (defer_verify_heat) {
            // Read-only protection of warm decode residents: defer all w_long/heat/age updates to commit_verify_heat().
            s.policy.prepare_verify_deferred(layer, bank->cap, bank->ids, bank->ages, protected_slots, use_prob_lru);
        } else {
            policy_snap = s.policy.save_layer(layer);
            s.policy.prepare_decode(layer, bank->cap, bank->ids, bank->ages, missing, protected_slots, use_prob_lru,
                                    int(needed.size()), verify_tokens, /*do_decay=*/true, &needed);
        }
    }
    // Slots of their own size: only a slot that holds the expert is a target. Up to top-k experts always find one beside each
    // other (sized_slots.hpp); a larger set is checked here, before any copy, and each choice leaves room for the misses
    // still to come. Empty slots are shared out first: the smallest that fits, so a full bank keeps a place for every expert.
    std::vector<int> empty_for;                                                     // per miss, -1: takes a victim
    std::vector<uint8_t> taken, unfit;                                              // slots of needed experts; no target for this miss
    const bool crowded = bank->sized && int(needed.size()) > bank->sized->at_once() && !missing.empty();
    if (bank->sized && !missing.empty()) {
        if (crowded && std::any_of(bank->dripping.begin(), bank->dripping.end(), [](uint8_t d) { return d != 0; })) s.drip_join();
        empty_for = bank->place(missing, bank->occupied());
        taken.assign(size_t(bank->cap), 0);
        for (int id : needed) if (s.where[id] >= 0) taken[size_t(s.where[id])] = 1;
        if (crowded) for (int j : bank->place(missing, taken)) if (j < 0) throw std::invalid_argument("mixed cache: active set exceeds slots");
    }
    const auto leaves_room = [&](size_t in_idx, int slot) {
        if (!crowded || in_idx + 1 >= missing.size()) return true;
        auto closed = taken; closed[size_t(slot)] = 1;
        const std::vector<int> rest(missing.begin() + ptrdiff_t(in_idx) + 1, missing.end());
        const auto at = bank->place(rest, closed);
        return std::all_of(at.begin(), at.end(), [](int j) { return j >= 0; });
    };
    const auto usable = [&](int j) { return unfit.empty() || !unfit[size_t(j)]; };
    try {
    for (size_t in_idx = 0; in_idx < incoming.size(); ++in_idx) {
        if (gpu_repack) {
            const int slot_h = int(in_idx & 1u);
            checked(s.raw_repack.wait_host_slot(slot_h));
            auto * pool = s.start_repack_pool();
            if (!pool) throw std::logic_error("mixed cache: repack pool unavailable");
            pool->run(3, [&](int p) {
                const char * raw_ptr = read_expert_slice(incoming[in_idx].payload[p], 0, gpu_raw_bytes[size_t(p)]);
                std::memcpy(s.raw_repack.host[slot_h] + gpu_raw_off[size_t(p)],
                            raw_ptr, gpu_raw_bytes[size_t(p)]);
            });
        } else if (pipeline && in_idx % kLoaderLot == 0) {
            if (in_idx) {
                s.swap_staging();
                if (s.staging_ready) checked(cudaEventSynchronize(s.staging_ready));
            }
            // The caller and pool workers fill this half while DMA reads the other one.
            repack(in_idx, std::min(kLoaderLot, incoming.size() - in_idx));
        } else if (early_dma) {
            // Each small miss uses its own disjoint staging slice; overlap DMA with repacking the next half or expert.
            if (in_idx == 0 && half_first) repack_half(0, 0);
            else repack(in_idx, 1, in_idx);
        }
        auto & item = incoming[in_idx];
        const int id = item.id;
        auto & payload = item.payload;
        if (stream_payloads) {
            payload = pending[read_at].get(); pending[read_at++] = {};
            for (int p=0; p<3; ++p) {
                s.validate(payload[p],layer,p,bank);
                if (bank->stride[p] && (!payload[p].row_layout || bank->aux_stride[p] || payload[p].bytes.size != bank->stride[p]))
                    throw std::invalid_argument("mixed cache: async source differs from bank row layout");
            }
        }
        int target = -1;
        if (bank->sized) {
            unfit.assign(size_t(bank->cap), 0);
            for (int j = 0; j < bank->cap; ++j) unfit[size_t(j)] = taken[size_t(j)] || !bank->fits(j, id);
            const int e = empty_for[in_idx];
            if (e >= 0 && !taken[size_t(e)] && bank->ids[size_t(e)] < 0 && leaves_room(in_idx, e)) target = e;
        }
        while (target < 0) {  // once, unless the slot found is one a later miss cannot do without
        double vt = 0;  // value of the current target (computed when it changes, not on every slot)
        const bool by_heat = s.adaptive_heat || !host_coherent();
        bool skipped_drip = false;
        // Reclaim empty or transient scan-bypass slots (`bank->scan_transient != 0`) before evicting any
        // VRAM-exclusive resident on non-scan promotions (`!protect_scan`), preferring idle slots first.
        if (!protect_scan) {
            for (int pass = 0; pass < (disjoint_overlap ? 2 : 1) && target < 0; ++pass) {
                for (int j = 0; j < bank->cap; ++j) {
                    const int old = bank->ids[j];
                    if (is_needed(old) || !usable(j) || (j < int(bank->dripping.size()) && bank->dripping[size_t(j)])) continue;
                    if (pass == 0 && disjoint_overlap && bank->in_use[size_t(j)]) continue;
                    if (old < 0) { target = j; break; }
                    if (bank->scan_transient[size_t(j)] != 0) {
                        if (target < 0 || bank->ages[j] < bank->ages[target]) target = j;
                    }
                }
            }
        }
        if (target < 0 && use_adaptive) {
            target = s.policy.pick_victim(layer, bank->ids, bank->ages, bank->dripping, is_needed, protected_slots, use_prob_lru, skipped_drip,
                                          disjoint_overlap ? &bank->in_use : nullptr, unfit.empty() ? nullptr : &unfit);
        } else if (target < 0) for (int pass = 0; pass < (disjoint_overlap ? 2 : 1) && target < 0; ++pass) for (int j = 0; j < bank->cap; ++j) {
            const int old = bank->ids[j]; if (is_needed(old) || !usable(j)) continue;
            if (bank->dripping[size_t(j)]) { skipped_drip = true; continue; }  // the drip batch still writes it
            if (disjoint_overlap && pass == 0 && bank->in_use[size_t(j)]) continue;
            if (old < 0) { target = j; break; }
            if (by_heat) {
                const double vj = s.heat_of(layer, old);
                if (target < 0 || vj < vt || (vj == vt && bank->ages[j] < bank->ages[target])) { target = j; vt = vj; }
                continue;
            }
            const double vj = slot_value(*bank, j, s.frequency[size_t(layer) * s.experts + old], s.clock);
            if (target < 0 || vj < vt || (vj == vt && s.clock - bank->ages[j] < s.clock - bank->ages[target])) { target = j; vt = vj; }
        }
        if (target < 0 && skipped_drip) {  // every free victim is being dripped: wait for the batch, then take the stalest
            s.drip_join();
            for (int j = 0; j < bank->cap; ++j) {
                const int old = bank->ids[j]; if (is_needed(old) || !usable(j)) continue;
                if (old < 0) { target = j; break; }
                if (target < 0 || bank->ages[j] < bank->ages[target]) target = j;
            }
        }
        if (target < 0 || leaves_room(in_idx, target)) break;
        unfit[size_t(target)] = 1; target = -1;
        }
        if (target < 0) throw std::logic_error("mixed cache: no unpinned slot");
        if (!waited_cur_release && bank->in_use[size_t(target)]) {
            if (gpu_repack) checked(s.raw_repack.wait_event(bank->released)); else checked(cudaStreamWaitEvent(up, bank->released, 0));
            waited_cur_release = true;
        }
        if (bank->sized) taken[size_t(target)] = 1;
        bank->inflight[target] = 0;
        if (bank->ids[target] >= 0) ++s.counters.evictions;
        // a parked expert is in VRAM already: a hit with a device-to-device move, not a fetch
        const int pick_space = s.park && split && s.registered && !host_coherent() && State::expert_bytes(*bank) <= s.space_bytes
                             ? s.park->pickup({layer, id}) : -1;
        const int old_id = bank->ids[target];
        const bool old_transient = bank->scan_transient[size_t(target)] != 0;
        if (split && old_id >= 0 && !old_transient && (tier_do_demote || tier_warm_scan_demote)) {
            const uint16_t hint = s.demote_freq_hint(layer, old_id);
            if (char * home = s.tier->demote(layer, old_id, s.tier_fence, hint)) {
                demoted.push_back(old_id);
                const size_t d2h_b = for_each_bank_plane(*bank, target, old_id, [&](char * dev, size_t po, size_t bytes) {
                    back_dst.push_back(home + po); back_src.push_back(dev); back_bytes.push_back(bytes);
                }, col_down_tier);
                if (col_down_tier) {
                    back_col_down.push_back(State::make_bank_down_d2h_job(*bank, target, home, down_po));
                }
                ++s.counters.demote_copies;
                s.counters.demote_bytes += d2h_b;
                dma_issued = true;
            } else if (s.tier->peek(layer, old_id) >= 0) {
                ++s.counters.demote_skipped;
            }
        } else if (s.tier && old_id >= 0 && !temporary_slots && !bank->temporary) {
            s.tier->restore_if_held(layer, old_id);
        }
        s.note_evict(layer, *bank, target);
        if (demand_accounting && pick_space < 0) s.note_fetch(layer, id, State::expert_bytes(*bank));
        bank->ids[target] = -1; bank->speculative[target] = 0;
        bank->scan_transient[size_t(target)] = (!tier_do_release && scan_bypass) ? 1u : 0u;
        const char * packed_src = item.prepacked;  // resolved and validated once before sizing and upload
        // a host tier lends its blocks to the copy path only (the loader would upload an untiled layout into tiled banks)
        if (s.tier && !packed_src && pick_space < 0) throw std::runtime_error("not enough free system memory: the RAM kept for experts is smaller than one layer needs; "
            "close other programs or use a smaller --context");
        if ((packed_src || pick_space >= 0) && s.registered && split && (s.tier || !host_coherent())) {
            // F25: on a PCIe GPU split-mode misses go by the copy engine straight into the slot on the miss stream: zero-copy kernels
            // beside the compute stream faulted / hung the 3090's front end in long decodes, and in compute-stream order they cost ~10 %
            // decode. GB10 (C2C, coherent host memory) never faulted and reads host memory faster by kernel: it keeps zero-copy,
            // except from a host tier, whose blocks are released and reused in the order of these copies.
            // queued here, submitted as one cudaMemcpyBatchAsync after the loop (same stream position: nothing else is
            // enqueued on `up` in between); perf test 10-29 on the 3090: 1.6 -> 0.45 us of host per copy, 24.0 -> 26.1 GB/s
            const TQKey key{layer, id};
            const bool flying = s.queue.in_flight(key);
            const int space = pick_space;
            if (space >= 0) {  // a guess brought it: no second copy over the link (its copy is ahead on this stream)
                if (flying) (void) s.queue.demand(key);
                const char * from = s.pf_staging + size_t(space) * s.space_bytes;
                const size_t off = for_each_bank_plane(*bank, target, id, [&](char * dev, size_t po, size_t bytes) {
                    picked.push_back({from + po, dev, bytes});
                });
                ++s.counters.pickups; ++s.prefetch_used;
                if (s.tier && tier_do_release) s.tier->release(layer, id);
                s.trace.note(TQTrace::Pickup, key, space, picked.back().dst, from, off);
                batch_commit.push_back({id, target});
            } else {
            (void) s.queue.demand(key);
            const int p0 = bank->stride[0] ? 0 : 1;
            s.trace.note(TQTrace::Demand, key, -1, static_cast<char *>(const_cast<void *>(bank->matrices[p0].p)) + bank->at(p0, target), packed_src, State::expert_bytes(*bank));
            const size_t off = for_each_bank_plane(*bank, target, id, [&](char * dev, size_t po, size_t bytes) {
                batch_dst.push_back(dev); batch_src.push_back(packed_src + po); batch_bytes.push_back(bytes);
                ++s.counters.miss_copies;
            }, col_down_tier);
            if (col_down_tier) {
                h2d_col_down.push_back(State::make_bank_down_h2d_job(*bank, target, packed_src, down_po));
                s.counters.miss_copies += 2;
            }
            s.counters.transfer_bytes += off; s.counters.miss_copy_bytes += off; dma_issued = true;
            if (tier_streamed_staging) used_staging_up = true;
            batch_commit.push_back({id, target});
            if (s.tier && tier_do_release) s.tier->release(layer, id);  // exclusive: the bank holds it now (the block frees after this copy)
            }
        } else if (packed_src && s.registered) {
            // Kernel reads straight from pinned host memory: demand misses skip the H2D DMA queue behind prefetches.
            const size_t off = for_each_bank_plane(*bank, target, id, [&](char * dev, size_t po, size_t bytes) {
                direct.push_back({packed_src + po, dev, bytes});
            }, col_down_tier);
            if (col_down_tier) {
                h2d_col_down.push_back(State::make_bank_down_h2d_job(*bank, target, packed_src, down_po));
                dma_issued = true;
            }
            if (tier_streamed_staging) {
                if (split) used_staging_up = true;
                else used_staging_stream = true;
            }
            s.counters.transfer_bytes += off;
            batch_commit.push_back({id, target});
        } else if (packed_src) {
            const size_t total = s.compact_host_block(*bank) ? SizedSlots::total(bank->sized->of(id)) : State::expert_bytes(*bank);
            idle_host(); std::memcpy(s.staging + offset, packed_src, total);
            for_each_bank_plane(*bank, target, id, [&](char * dev, size_t po, size_t bytes) {
                scatter.push_back({s.device_staging + offset + po, dev, bytes});
            });
            offset += total;
            s.counters.transfer_bytes += total;
            batch_commit.push_back({id, target});
        } else if (gpu_repack) {
            const int slot_h = int(in_idx & 1u);
            dma_issued = true;
            tqllm_cuda::UdqSplitJob job{};
            for (int p = 0; p < 3; ++p) {
                const auto & destination = bank->matrices[p];
                const int cols = p == 2 ? layer_ff : s.hidden, rows = p == 2 ? s.hidden : layer_ff;
                const bool ptiled = s.tiled_experts && (rows % 16) == 0 && (cols % 128) == 0;
                job.plane[p] = {
                    s.raw_repack.dev[slot_h] + gpu_raw_off[size_t(p)],
                    static_cast<char *>(const_cast<void *>(destination.p)) + bank->at(p, target),
                    static_cast<char *>(const_cast<void *>(destination.aux)) + size_t(target) * bank->aux_stride[p],
                    gpu_repack_blocks[size_t(p)], gpu_repack_kind[size_t(p)], cols / 256, ptiled,
                };
            }
            checked(s.raw_repack.submit_slot(slot_h, gpu_raw_slot_bytes, up, job));
            s.counters.transfer_bytes += gpu_raw_slot_bytes;
            ++s.counters.loader_miss_lots;
            batch_commit.push_back({id, target});
        } else if (!repacked.empty()) {
            if (early_dma && in_idx == 0 && half_first) {
                auto queue_half = [&](int part) {
                    for (int p = 0; p < 3; ++p) {
                        if (!bank->stride[p]) continue;
                        const auto & destination = bank->matrices[p];
                        const size_t half_w = bank->stride[p] / 2, half_aux = bank->aux_stride[p] / 2;
                        batch_dst.push_back(static_cast<char *>(const_cast<void *>(destination.p)) +
                                            bank->at(p, target) + size_t(part) * half_w);
                        batch_src.push_back(repacked[0].p[size_t(p)]); batch_bytes.push_back(half_w);
                        s.counters.transfer_bytes += half_w;
                        if (half_aux) {
                            batch_dst.push_back(static_cast<char *>(const_cast<void *>(destination.aux)) +
                                                size_t(target) * bank->aux_stride[p] + size_t(part) * half_aux);
                            batch_src.push_back(repacked[0].aux[size_t(p)]); batch_bytes.push_back(half_aux);
                            s.counters.transfer_bytes += half_aux;
                        }
                        offset += half_w + half_aux;
                    }
                };
                // Submit the first half immediately so PCIe DMA overlaps with CPU repacking of the second half.
                queue_half(0);
                dma_issued = true; used_staging_up = true;
                batch_commit.push_back({id, target});
                flush_batch();
                ++s.counters.loader_miss_lots;
                repack_half(0, 1);
                queue_half(1);
                flush_batch();
                ++s.counters.loader_miss_lots;
            } else {
                const auto & r = repacked[pipeline ? in_idx % kLoaderLot : early_dma ? 0 : in_idx];
                for (int p = 0; p < 3; ++p) {
                    if (!bank->stride[p]) continue;
                    const auto & destination = bank->matrices[p];
                    batch_dst.push_back(static_cast<char *>(const_cast<void *>(destination.p)) + bank->at(p, target));
                    batch_src.push_back(r.p[size_t(p)]); batch_bytes.push_back(bank->held_bytes(p, id));
                    s.counters.transfer_bytes += bank->held_bytes(p, id);
                    if (bank->aux_stride[p]) {
                        batch_dst.push_back(static_cast<char *>(const_cast<void *>(destination.aux)) + size_t(target) * bank->aux_stride[p]);
                        batch_src.push_back(r.aux[size_t(p)]); batch_bytes.push_back(bank->aux_stride[p]);
                        s.counters.transfer_bytes += bank->aux_stride[p];
                    }
                    offset += bank->stride[p] + bank->aux_stride[p];
                }
                dma_issued = true; used_staging_up = true;
                batch_commit.push_back({id, target});
                if (early_dma) {
                    // Submit each completed expert immediately so PCIe DMA overlaps with CPU repacking of the next miss.
                    flush_batch();
                    ++s.counters.loader_miss_lots;
                }
            }
        } else
        for (int p = 0; p < 3 && (idle_host(), true); ++p) {
            if (!bank->stride[p]) continue;
            const int cols = p == 2 ? layer_ff : s.hidden, rows = p == 2 ? s.hidden : layer_ff;
            // Repack straight into pinned staging; the loader's row data and aux land there back to back.
            Upload stage = [&](const void * data, size_t bytes) {
                if (offset + bytes > s.staging_bytes) throw std::invalid_argument("mixed cache: staging overflow");
                std::memcpy(s.staging + offset, data, bytes); const void * at = s.staging + offset;
                offset += bytes; return at;
            };
            if (s.staged_misses) {
                const auto & destination = bank->matrices[p];
                std::memcpy(s.staging + offset, read_expert_slice(payload[p], 0, bank->stride[p]), bank->stride[p]);
                checked(cudaMemcpyAsync(static_cast<char *>(const_cast<void *>(destination.p)) + bank->at(p, target),
                        s.staging + offset, bank->held_bytes(p, id), cudaMemcpyHostToDevice, up));
                offset += bank->stride[p]; s.counters.transfer_bytes += bank->held_bytes(p, id);
                dma_issued = true; used_staging_up = true;
                continue;
            }
            const char * raw_ptr = read_expert_slice(payload[p], 0, payload[p].bytes.size);
            const auto m = expert_weight_format(payload[p].type)->load(
                std::vector<char>(raw_ptr, raw_ptr + payload[p].bytes.size), rows, cols, stage, nullptr);
            const auto & destination = bank->matrices[p];
            if (m.fmt != destination.fmt || m.type != destination.type) throw std::invalid_argument("mixed cache: per-expert runtime format changed");
            State::tile_buf_if(s.tiled_experts, m.fmt, const_cast<char *>(static_cast<const char *>(m.p)), bank->stride[p], rows, cols);
            checked(cudaMemcpyAsync(static_cast<char *>(const_cast<void *>(destination.p)) + bank->at(p, target),
                                    m.p, bank->held_bytes(p, id), cudaMemcpyHostToDevice, s.stream));
            used_staging_stream = true;
            s.counters.transfer_bytes += bank->held_bytes(p, id);
            if (bank->aux_stride[p]) {
                checked(cudaMemcpyAsync(static_cast<char *>(const_cast<void *>(destination.aux)) + size_t(target) * bank->aux_stride[p],
                                        m.aux, bank->aux_stride[p], cudaMemcpyHostToDevice, s.stream));
                s.counters.transfer_bytes += bank->aux_stride[p];
            }
        }
        bank->ids[target] = id; bank->ages[target] = demand_accounting ? ++s.clock : 0; bank->pf_age[target] = 0; s.where[id] = target;
        if (demand_accounting) { if (pick_space >= 0) ++s.counters.hits; else ++s.counters.misses; }
        if (stream_payloads) payload = {}; // pinned staging owns the bytes until its completion event
        if (pipeline && ((in_idx + 1) % kLoaderLot == 0 || in_idx + 1 == incoming.size())) {
            flush_batch();
            ++s.counters.loader_miss_lots;
            if (!s.staging_ready) checked(cudaEventCreateWithFlags(&s.staging_ready, cudaEventDisableTiming | cudaEventBlockingSync));
            checked(cudaEventRecord(s.staging_ready, up));
        }
    }
    flush_batch();
    if (!scatter.empty()) {
        checked(cudaMemcpyAsync(s.device_staging, s.staging, offset, cudaMemcpyHostToDevice, s.stream));
        used_staging_stream = true;
        tqllm_cuda::scatter_copy(scatter.data(), int(scatter.size()), s.stream);
    }
    constexpr int kZeroCopyParts = 2;  // blocks per item for kernel reads of pinned memory
    // Zero-copy misses: on the miss stream on GB10 (never faulted, fastest there); otherwise only without split mode.
    // Zero-copy kernel reads of pinned host memory only where the GPU reads host memory coherently (GB10): on PCIe GPUs
    // they fault the card's front end under load (F25, G2: Xid 31/32 in this and other processes), so misses without a
    // miss stream take the copy engine too
    if (!direct.empty() && host_coherent()) {
        s.counters.zero_copy_items += direct.size();
        tqllm_cuda::scatter_copy(direct.data(), int(direct.size()), split ? up : s.stream, kZeroCopyParts);
    } else
        for (const auto & d : direct) { checked(cudaMemcpyAsync(d.dst, d.src, d.bytes, cudaMemcpyHostToDevice, split ? up : s.stream)); ++s.counters.miss_copies; }
    if (!picked.empty()) tqllm_cuda::scatter_copy(picked.data(), int(picked.size()), up);
    if (!pipeline && (used_staging_up || used_staging_stream)) {
        if (!s.staging_ready) checked(cudaEventCreateWithFlags(&s.staging_ready, cudaEventDisableTiming | cudaEventBlockingSync));
        if (used_staging_up && used_staging_stream && up != s.stream) {
            if (!s.staging_join) checked(cudaEventCreateWithFlags(&s.staging_join, cudaEventDisableTiming));
            checked(cudaEventRecord(s.staging_join, s.stream));
            checked(cudaStreamWaitEvent(up, s.staging_join, 0));
            checked(cudaEventRecord(s.staging_ready, up));
        } else {
            checked(cudaEventRecord(s.staging_ready, used_staging_up ? up : s.stream));
        }
    }
    if (gpu_repack) checked(s.raw_repack.join_last(incoming.size(), up));
    if (split && (!scatter.empty() || !direct.empty() || dma_issued || !picked.empty())) {
        if (!s.miss_done) checked(cudaEventCreateWithFlags(&s.miss_done, cudaEventDisableTiming));
        checked(cudaEventRecord(s.miss_done, up)); s.miss_pending = true;
    }
    // Not split: the copies above ran on the cache's own stream. A caller reading on cudaStreamPerThread (the other stream
    // every wait in this file covers) is not ordered behind them unless it waits here.
    if (!split && s.stream != cudaStreamPerThread && (!scatter.empty() || !direct.empty() || dma_issued || !picked.empty())) {
        if (!s.miss_done) checked(cudaEventCreateWithFlags(&s.miss_done, cudaEventDisableTiming));
        checked(cudaEventRecord(s.miss_done, s.stream)); checked(cudaStreamWaitEvent(cudaStreamPerThread, s.miss_done, 0));
    }
    if (!demoted.empty()) bank->miss_d2h_pending = true;
    if (s.tier && (dma_issued || !direct.empty() || !picked.empty())) s.tier_epoch();
    } catch (...) {
        if (restore_policy_on_err) s.policy.restore_layer(layer, policy_snap);
        for (auto [id, target] : batch_commit) {
            if (bank->ids[target] == id) { bank->ids[target] = -1; bank->scan_transient[size_t(target)] = 0; }
            if (s.where[id] == target) s.where[id] = -1;
        }
        // A later read or submission may fail after earlier records started DMA. Drain every submitted stream.
        if (!s.tier && !pipeline && !early_dma && !gpu_repack) try { flush_batch(); } catch (...) {}
        if (dma_issued || used_staging_up || !direct.empty() || !picked.empty()) cudaStreamSynchronize(up);
        if (gpu_repack) s.raw_repack.drain_noexcept();
        if (used_staging_stream || !scatter.empty() || (!split && !direct.empty())) cudaStreamSynchronize(s.stream);
        for (int id : demoted) s.tier->discard(layer, id);
        if (pipeline || early_dma || gpu_repack) {
            // run() has finished every repack task even on error; leave the next prepare on the serial path.
            s.repack_pool.reset();
            s.pipeline_loader_misses = false;
        }
        throw;
    }
    if (s.park) {  // this layer runs now: its queued guesses are useless, its parked ones become dead letters
        s.queue.layer_ran(layer); s.park->set_running(layer); s.park->layer_passed(layer);
        if (split) s.pump();
    }
    std::vector<int> physical; physical.reserve(ids.size());
    for (int id : ids) physical.push_back(s.where[id]);
    if (!demand_accounting) return physical;
    s.missed.assign(ids.size(), 0);
    for (const auto & in : incoming) s.mark[in.id] = s.gen + 0x80000000u;  // tag misses for the per-assignment mask
    for (size_t a = 0; a < ids.size(); ++a) s.missed[a] = s.mark[ids[a]] == s.gen + 0x80000000u ? 1 : 0;
    for (const auto & in : incoming) s.mark[in.id] = s.gen;
    s.counters.hits += needed.size() - incoming.size();
    if (defer_verify_heat) {
        // Place all newly loaded speculative misses at age 0 (lowest LRU priority in probation) and record
        // them so commit_verify_heat() adapts w_long and promotes ages only for the accepted prefix.
        auto & vm = s.verify_misses[size_t(layer)];
        for (const auto & in : incoming) {
            const int sl = s.where[in.id];
            if (sl >= 0 && sl < int(bank->ages.size())) bank->ages[size_t(sl)] = 0;
            if (std::find(vm.begin(), vm.end(), in.id) == vm.end()) vm.push_back(in.id);
        }
    } else {
        s.verify_misses[size_t(layer)].clear();
        for (int id : ids) { ++s.frequency[size_t(layer) * s.experts + id]; bank->ages[s.where[id]] = ++s.clock; }
        if (!prefill_lot || !protect_scan) {
            for (int id : needed) {
                const size_t k = size_t(layer) * s.experts + id;
                s.heat[k] = s.heat_of(layer, id) + 1.f; s.heat_at[k] = s.layer_uses[size_t(layer)];
            }
        }
        if (use_adaptive && !temporary_slots) {
            if (prefill_lot) s.policy.credit_prefill_lot(layer, needed);
            else {
                if (incoming.empty()) s.policy.decay_layer(layer, ExpertHeatPolicy::kShortDecay, ExpertHeatPolicy::kLongDecay);
                s.policy.credit_decode(layer, needed, verify_tokens > 1 ? (1.0f / float(verify_tokens)) : 1.0f);
            }
        }
    }
    if (!same_layer_hit) std::fill(bank->in_use.begin(), bank->in_use.end(), 0);
    for (int id : needed) bank->in_use[size_t(s.where[id])] = 1;
    bank->touched = ++s.clock; s.active = layer; return physical;
}

std::vector<int> MixedExpertCache::prepare_for_compute(int layer, const std::vector<int> & ids, int temporary_slots) {
    auto physical = prepare(layer, ids, temporary_slots);
    wait_misses();
    return physical;
}

void MixedExpertCache::sync_host_tier_epochs() { state_->tier_sync_evs(); }

void MixedExpertCache::set_layer_slots(const std::vector<int> & caps) {
    auto & s = *state_;
    if (!s.banks.empty()) throw std::logic_error("mixed cache: per-layer slots must be set before the first bank");
    if (int(caps.size()) != s.layers) throw std::invalid_argument("mixed cache: per-layer slots need one count per layer");
    for (int l = 0; l < s.layers; ++l) {
        const int c = caps[size_t(l)];
        if (c <= 0 || c > s.experts || int64_t(c) * std::max(s.hidden, s.ff_of(l)) > std::numeric_limits<int>::max())
            throw std::invalid_argument("mixed cache: per-layer slot count out of range");
    }
    s.layer_cap = caps; s.layer_plan = caps;
}

void MixedExpertCache::set_layer_ff(const std::vector<int> & per_layer) {
    auto & s = *state_;
    if (!s.banks.empty() || !s.saved_cap.empty())
        throw std::logic_error("mixed cache: per-layer ff must be set before the first bank or probe");
    if (int(per_layer.size()) != s.layers)
        throw std::invalid_argument("mixed cache: per-layer ff needs one size per layer");
    for (int l = 0; l < s.layers; ++l) {
        const int f = per_layer[size_t(l)];
        if (f <= 0 || int64_t(std::max(s.capacity, s.cap_of(l))) * std::max(s.hidden, f) > std::numeric_limits<int>::max())
            throw std::invalid_argument("mixed cache: per-layer ff out of range");
    }
    s.layer_ff = per_layer;
}

}  // namespace tqllm
