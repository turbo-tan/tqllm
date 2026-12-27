#include "mixed_expert_cache_state.hpp"

namespace tqllm {
bool MixedExpertCache::prefetch_released(int layer, const std::vector<int> & ids, cudaStream_t copy) {
    auto & s = *state_;
    if (s.tier && !s.tier_prefetch) return false;
    if (!s.prepacked || !s.registered || layer < 0 || layer >= s.layers || layer == s.active) return false;
    auto it = s.banks.find(layer);
    if (it == s.banks.end() || !it->second->used) return false;
    prefetch_impl(layer, ids, copy, true); return true;
}
void MixedExpertCache::prefetch(int layer, const std::vector<int> & ids, cudaStream_t copy) { prefetch_impl(layer, ids, copy, false); }
void MixedExpertCache::prefetch_impl(int layer, const std::vector<int> & ids, cudaStream_t copy, bool after_release) {
    auto & s = *state_;
    if (s.tier && !s.tier_prefetch) return;
    if (!s.prepacked || !s.registered || layer < 0 || layer >= s.layers) return;
    auto it = s.banks.find(layer); if (it == s.banks.end()) return;  // bank shape comes from a real prepare first
    auto * bank = it->second.get();
    if (!host_coherent()) {
        // PCIe: guesses go through the queue into the park (TQueue consumer); `copy` is not used, the link is the cache's own
        if (!s.miss_stream || !s.park || State::expert_bytes(*bank) > s.space_bytes) { ++s.counters.pf_skipped; return; }
        for (size_t q = 0; q < ids.size(); ++q) {
            const int id = ids[q]; if (id < 0 || id >= s.experts) continue;
            const TQKey key{layer, id};
            if (s.park->holds(key) || std::find(bank->ids.begin(), bank->ids.end(), id) != bank->ids.end()) continue;
            const auto before = s.queue.stats().pushed;
            s.queue.push(key, after_release ? 0 : int(q) >= s.pf_strict_from ? 2 : 1);  // released: the next token's own experts
            if (s.queue.stats().pushed != before) s.trace.note(TQTrace::Queued, key, -1, nullptr, nullptr, 0);
        }
        s.pump(); return;
    }
    if (s.tier) return;  // a host tier lends blocks to the TQueue link only
    // Keep the caller's rank order; entries from strict_from on (ranks 4-6) are only admitted over a stale or rarely
    // used victim (policy found by trace replay).
    std::vector<int> wanted; wanted.reserve(ids.size());
    {
        std::set<int> seen, resident(bank->ids.begin(), bank->ids.end());
        for (size_t q = 0; q < ids.size(); ++q) {
            const int id = ids[q];
            if (resident.count(id) || !seen.insert(id).second) continue;
            wanted.push_back(int(q) >= s.pf_strict_from ? -2 - id : id);  // negative: strict admission
        }
    }
    if (wanted.empty()) return;
    for (int wid : wanted) {
        const int id = wid < -1 ? -2 - wid : wid;
        if (id < 0 || id >= s.experts) continue;
        if (const char * src = s.prepacked(layer, id)) s.validate_prepacked(*bank, src);
    }
    std::set<int> keep(ids.begin(), ids.end());
    if (after_release) checked(cudaStreamWaitEvent(copy, bank->released, 0));  // last reader: the bank's previous use
    else {
        // The compute stream may still read this bank (previous token): order the copies after it.
        if (!s.order_ev) checked(cudaEventCreateWithFlags(&s.order_ev, cudaEventDisableTiming));
        checked(cudaEventRecord(s.order_ev, s.stream)); checked(cudaStreamWaitEvent(copy, s.order_ev, 0));
    }
    if (s.miss_pending) checked(cudaStreamWaitEvent(copy, s.miss_done, 0));  // demand misses keep the link first
    const size_t total = State::expert_bytes(*bank);
    constexpr int kCap = kPfBatch;
    if (!s.grow_pf(kCap * total)) { ++s.counters.pf_skipped; return; }
    std::vector<tqllm_cuda::ScatterItem> items; int staged = 0;
    auto flush = [&] {
        if (!items.empty()) tqllm_cuda::scatter_copy(items.data(), int(items.size()), copy);
        items.clear(); staged = 0;
    };
    for (int wid : wanted) {
        const bool strict = wid < -1; const int id = strict ? -2 - wid : wid;
        if (id < 0 || id >= s.experts) continue;
        int target = -1;
        for (int j = 0; j < bank->cap; ++j) {
            const int old = bank->ids[j]; if (keep.count(old) || bank->dripping[size_t(j)] || !bank->fits(j, id)) continue;
            if (target < 0 || old < 0) { target = j; if (old < 0) break; continue; }
            const double vj = slot_value(*bank, j, s.frequency[size_t(layer) * s.experts + old], s.clock);
            const double vt = slot_value(*bank, target, s.frequency[size_t(layer) * s.experts + bank->ids[target]], s.clock);
            if (vj < vt || (vj == vt && s.clock - bank->ages[j] < s.clock - bank->ages[target])) target = j;
        }
        if (const int e = bank->sized ? bank->smallest_empty(id, [](int) { return false; }) : -1; e >= 0) target = e;
        if (target < 0) { if (bank->sized) continue; break; }
        if (strict && bank->ids[target] >= 0) {
            const uint64_t age = s.clock - bank->ages[target], f = s.frequency[size_t(layer) * s.experts + bank->ids[target]];
            constexpr double decay = kValueDecay, mage = 8.0, mval = 2.0;  // a victim younger than mage with value >= mval stays
            constexpr uint64_t mf = 4;                                       // ... and so does one used >= mf times within 2 x mage
            const double val = double(f) / (1.0 + decay * double(age));
            if ((double(age) < mage && val >= mval) || (f >= mf && double(age) < 2 * mage)) continue;  // fresh or hot victim: skip
        }
        const char * src = s.prepacked(layer, id);
        if (!src) continue;
        if (bank->ids[target] >= 0) ++s.counters.evictions;
        s.note_evict(layer, *bank, target); s.note_fetch(layer, id, total);
        if (staged == kCap) flush();
        char * stage = s.pf_staging + size_t(staged) * total;
        checked(cudaMemcpyAsync(stage, src, total, cudaMemcpyHostToDevice, copy));  // the expert's packed block in one DMA
        s.counters.pf_copy_bytes += total;
        const size_t off = for_each_bank_plane(*bank, target, id, [&](char * dev, size_t po, size_t bytes) {
            items.push_back({stage + po, dev, bytes});
        });
        ++staged;
        s.counters.transfer_bytes += off; ++s.prefetch_count;
        bank->ids[target] = id; bank->ages[target] = ++s.clock; bank->speculative[target] = 1; bank->inflight[target] = 1; bank->scan_transient[size_t(target)] = 0; bank->pf_age[target] = s.clock;
        ++s.frequency[size_t(layer) * s.experts + id];
        keep.insert(id);
    }
    flush();
    if (!bank->ready) checked(cudaEventCreateWithFlags(&bank->ready, cudaEventDisableTiming));
    checked(cudaEventRecord(bank->ready, copy)); bank->pending = true; bank->ready_epoch = s.det_epoch;
}
void MixedExpertCache::queue_refill(int layer, const std::vector<int> & ids) {
    auto & s = *state_;
    if (layer < 0 || layer >= s.layers) return;
    std::vector<int> v;
    for (int id : ids) if (id >= 0 && id < s.experts) v.push_back(id);
    if (!s.drip_slots && !(s.loader_drip && (!s.prepacked || s.tier))) {  // a loader/tier drip keeps the caller's order (DS41: prompt tail first)
        const uint64_t * f = s.frequency.data() + size_t(layer) * s.experts;
        std::stable_sort(v.begin(), v.end(), [f](int a, int b) { return f[a] > f[b]; });
    }
    if (v.empty()) s.refill_queue.erase(layer); else s.refill_queue[layer].assign(v.begin(), v.end());
}
bool MixedExpertCache::refill_queued() const { return !state_->refill_queue.empty(); }
int MixedExpertCache::drip_refill(size_t budget, bool ram_only) {
    auto & s = *state_;
    if (s.refill_queue.empty()) return 0;
    if ((!s.prepacked || s.tier) && s.loader_drip) return drip_from_loader(budget, ram_only);
    if (!s.prepacked || !s.registered || s.tier) { s.refill_queue.clear(); return 0; }  // pageable pack or tiered source: misses only
    if (s.drip_flying) {
        if (!s.copy_landed(s.drip_done, s.drip_epoch)) return 0;
        s.drip_flying = false;
    }
    s.drip_unmark();
    if (!s.drip) {
        int least = 0, greatest = 0; checked(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        checked(cudaStreamCreateWithPriority(&s.drip, cudaStreamNonBlocking, least));
    }
    if (!s.drip_done) checked(cudaEventCreateWithFlags(&s.drip_done, cudaEventDisableTiming));
    if (s.miss_pending && s.miss_done) checked(cudaStreamWaitEvent(s.drip, s.miss_done, 0));
    // the layers in the order they run: each bank's copies go together and its ready event follows them, so a layer's
    // next prepare waits for its own copies only (an event after the whole batch held the first layer for all of it)
    size_t per_layer = 0;
    for (const auto & [layer, q] : s.refill_queue) {
        const auto b = s.banks.find(layer);
        if (b != s.banks.end()) per_layer = std::max(per_layer, State::expert_bytes(*b->second));
    }
    const size_t quota = drip_quota(budget, per_layer, s.refill_queue.size());
    size_t used = 0; int issued = 0; bool recorded = false;
    struct DripFinish {
        State & s; int & issued; bool & recorded;
        ~DripFinish() { if (issued && !recorded) { (void) cudaEventRecord(s.drip_done, s.drip); s.drip_flying = true; s.drip_epoch = s.det_epoch; } }
    } drip_finish{s, issued, recorded};
    std::vector<void *> batch_dst; std::vector<const void *> batch_src; std::vector<size_t> batch_bytes;
    struct Planned { int slot, id; const char * src; };
    std::vector<Planned> planned;
    for (auto it = s.refill_queue.begin(); it != s.refill_queue.end() && used < budget;) {
        const int layer = it->first; auto & q = it->second;
        const auto b = s.banks.find(layer);
        State::Bank * bank = b == s.banks.end() ? nullptr : b->second.get();
        planned.clear(); size_t qi = 0; bool exhausted = false;
        if (bank) {
            size_t plan_used = used; const size_t exp_bytes = State::expert_bytes(*bank); int next_slot = 0;
            while (planned.size() < quota && plan_used < budget) {
                int slot = -1;
                while (!bank->sized && next_slot < bank->cap) {
                    if (bank->ids[size_t(next_slot)] < 0) { slot = next_slot++; break; }
                    ++next_slot;
                }
                if (slot < 0 && !bank->sized) { exhausted = true; break; }
                const char * src = nullptr;
                while (qi < q.size() &&
                       (std::find(bank->ids.begin(), bank->ids.end(), q[qi]) != bank->ids.end() ||
                        std::any_of(planned.begin(), planned.end(), [&](const Planned & p) { return p.id == q[qi]; })))
                    ++qi;
                src = qi < q.size() ? s.prepacked(layer, q[qi]) : nullptr;
                if (!src) { exhausted = true; break; }  // no empty slot or nothing left
                if (bank->sized) {
                    slot = bank->smallest_empty(q[qi], [&](int j) { return std::any_of(planned.begin(), planned.end(), [&](const Planned & p) { return p.slot == j; }); });
                    if (slot < 0) { ++qi; continue; }  // a guess never moves or evicts another expert
                }
                s.validate_prepacked(*bank, src);
                planned.push_back({slot, q[qi], src}); plan_used += exp_bytes; ++qi;
            }
        }
        if (exhausted) q.clear(); else if (qi > 0) q.erase(q.begin(), q.begin() + ptrdiff_t(qi));
        int here = 0; batch_dst.clear(); batch_src.clear(); batch_bytes.clear();
        for (const auto & item : planned) {
            const int slot = item.slot, id = item.id; const char * src = item.src;
            if (!here && bank->used && bank->released) checked(cudaStreamWaitEvent(s.drip, bank->released, 0));
            if (!here && bank->pending && bank->ready) checked(cudaStreamWaitEvent(s.drip, bank->ready, 0));
            const size_t off = for_each_bank_plane(*bank, slot, id, [&](char * dev, size_t po, size_t bytes) {
                batch_dst.push_back(dev); batch_src.push_back(src + po); batch_bytes.push_back(bytes);
            });
            // age 0: a queued expert the answer does not route to is the first victim, never one it uses
            bank->ids[size_t(slot)] = id; bank->ages[size_t(slot)] = 0; bank->scan_transient[size_t(slot)] = 0;
            if (s.drip_slots) { bank->dripping[size_t(slot)] = 1; s.drip_marked.push_back({layer, slot}); }
            else bank->inflight[size_t(slot)] = 1;
            s.counters.transfer_bytes += off; s.counters.pf_copy_bytes += off; ++s.prefetch_count;
            used += off; ++issued; ++here;
        }
        if (!batch_dst.empty())
            checked(tqllm_cuda::memcpy_batch_async(batch_dst.data(), batch_src.data(), batch_bytes.data(), batch_dst.size(), s.drip, true));
        if (here && !s.drip_slots) {
            if (!bank->ready) checked(cudaEventCreateWithFlags(&bank->ready, cudaEventDisableTiming));
            checked(cudaEventRecord(bank->ready, s.drip)); bank->pending = true; bank->ready_epoch = s.det_epoch;
        }
        if (!bank || q.empty()) it = s.refill_queue.erase(it); else ++it;
    }
    if (tqllm::debug_on("drip")) {
        size_t left = 0; for (const auto & [l, q] : s.refill_queue) left += q.size();
        std::fprintf(stderr, "DRIP %d experts %.1f MB, %zu layers / %zu experts still queued\n", issued, used / 1048576.0, s.refill_queue.size(), left);
    }
    if (issued) { checked(cudaEventRecord(s.drip_done, s.drip)); s.drip_flying = true; s.drip_epoch = s.det_epoch; recorded = true; }
    return issued;
}
// GGUF loader source (DS41, set_loader_drip): copies queued experts via the miss path into empty slots only, at least
// one per call (or 0 with `ram_only` if none are in HostTier RAM). Miss/heat accounting is undone (age 0, counted as
// prefetches), and completion stays tracked per-bank via `bank.ready` / `bank.pending`.
int MixedExpertCache::drip_from_loader(size_t budget, bool ram_only) {
    auto & s = *state_;
    if (s.miss_pending) s.wait_misses_impl();
    size_t used = 0; int issued = 0;
    for (auto it = s.refill_queue.begin(); it != s.refill_queue.end() && (used < budget || !issued);) {
        const int layer = it->first; auto & q = it->second;
        const auto b = s.banks.find(layer);
        if (b == s.banks.end() || (ram_only && s.tier && !s.tier->has_layer(layer))) {
            it = s.refill_queue.erase(it); continue;
        }
        State::Bank & bank = *b->second;
        const size_t per = State::expert_bytes(bank);
        const int empty = int(std::count(bank.ids.begin(), bank.ids.end(), -1));
        const bool filter_ram = ram_only && s.tier != nullptr;
        std::vector<int> batch;
        while (!q.empty() && int(batch.size()) < empty && ((!issued && batch.empty()) || used + per * (batch.size() + 1) <= budget)) {
            const int id = q.front(); q.pop_front();
            if (filter_ram && s.tier->peek(layer, id) < 0) continue;
            if (std::find(bank.ids.begin(), bank.ids.end(), id) == bank.ids.end() &&
                std::find(batch.begin(), batch.end(), id) == batch.end()) {
                batch.push_back(id);
                if (bank.sized && bank.place(batch, bank.occupied()).back() < 0) batch.pop_back();  // no empty slot holds it
            }
        }
        if (!batch.empty()) {
            const uint64_t bytes_before = s.counters.transfer_bytes;
            const auto slot = prepare_impl(layer, batch, 0, false, false, /*demand_accounting=*/false);
            s.counters.pf_copy_bytes += s.counters.transfer_bytes - bytes_before;
            s.prefetch_count += batch.size();
            cudaStream_t copies = s.miss_stream ? s.miss_stream : s.stream;
            if (!bank.ready) checked(cudaEventCreateWithFlags(&bank.ready, cudaEventDisableTiming));
            checked(cudaEventRecord(bank.ready, copies)); bank.pending = true; bank.ready_epoch = s.det_epoch;
            s.miss_pending = false;  // tracked per-bank via bank.ready; do not serialize s.stream across layers
            for (size_t i = 0; i < batch.size(); ++i) { bank.ages[size_t(slot[i])] = 0; bank.inflight[size_t(slot[i])] = 1; }
            used += per * batch.size(); issued += int(batch.size());
        }
        if (q.empty() || std::count(bank.ids.begin(), bank.ids.end(), -1) == 0) it = s.refill_queue.erase(it); else ++it;
    }
    return issued;
}
void MixedExpertCache::set_loader_drip(bool on) { state_->loader_drip = on; }
cudaStream_t MixedExpertCache::set_miss_stream(cudaStream_t m) {
    auto & s = *state_;
    if (!m) {
        checked(s.unbind_miss_stream());
        return nullptr;
    }
    s.bound = m;
    if (!s.own_miss) {
        int least = 0, greatest = 0; checked(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        checked(cudaStreamCreateWithPriority(&s.own_miss, cudaStreamNonBlocking, greatest));
    }
    return s.miss_stream = s.own_miss;
}
void MixedExpertCache::release_miss_stream(cudaStream_t mine) noexcept {
    if (mine && state_->bound == mine) (void) state_->unbind_miss_stream();
}
void MixedExpertCache::set_drip_slot_waits(bool on) { auto & s = *state_; s.drip_quiesce(); s.drip_slots = on; }
void MixedExpertCache::set_prefetch_strict(int from) { state_->pf_strict_from = from; }
void MixedExpertCache::set_guess_link_depth(int depth) { state_->queue.set_max_inflight(depth); }
bool MixedExpertCache::resident(int layer, int expert) const {
    const auto & s = *state_; auto it = s.banks.find(layer); if (it == s.banks.end()) return false;
    for (int id : it->second->ids) if (id == expert) return true;
    return false;
}
std::vector<int> MixedExpertCache::resident_experts(int layer) const {
    const auto it = state_->banks.find(layer);
    if (it == state_->banks.end()) return {};
    std::vector<int> ids;
    for (int id : it->second->ids) if (id >= 0) ids.push_back(id);
    std::sort(ids.begin(), ids.end());
    return ids;
}
std::vector<int> MixedExpertCache::hot_resident_experts(int layer) const {
    const auto & s = *state_;
    const auto it = s.banks.find(layer);
    if (it == s.banks.end()) return {};
    struct Entry { int id; float h; uint64_t fq; uint64_t age; };
    std::vector<Entry> rows;
    rows.reserve(size_t(it->second->cap));
    for (int j = 0; j < it->second->cap; ++j) {
        const int id = it->second->ids[size_t(j)];
        if (id < 0) continue;
        rows.push_back({id, s.adaptive_heat ? s.policy.blended(layer, id) : s.heat_of(layer, id),
                        s.frequency[size_t(layer) * s.experts + size_t(id)], it->second->ages[size_t(j)]});
    }
    std::sort(rows.begin(), rows.end(), [](const Entry & a, const Entry & b) {
        if (a.h != b.h) return a.h > b.h;
        if (a.fq != b.fq) return a.fq > b.fq;
        if (a.age != b.age) return a.age > b.age;
        return a.id < b.id;
    });
    std::vector<int> ids; ids.reserve(rows.size());
    for (const auto & r : rows) ids.push_back(r.id);
    return ids;
}
bool MixedExpertCache::full_bank(int layer, std::vector<int> & slot_of) const {
    const auto & s = *state_; auto it = s.banks.find(layer);
    if (it == s.banks.end() || it->second->pending || int(it->second->ids.size()) < s.experts) return false;
    for (uint8_t f : it->second->inflight) if (f) return false;
    for (uint8_t f : it->second->dripping) if (f) return false;
    slot_of.assign(size_t(s.experts), -1); int found = 0;
    const auto & ids = it->second->ids;
    for (int slot = 0; slot < int(ids.size()); ++slot)
        if (ids[slot] >= 0 && ids[slot] < s.experts && slot_of[size_t(ids[slot])] < 0) { slot_of[size_t(ids[slot])] = slot; ++found; }
    return found == s.experts;
}
void MixedExpertCache::set_batch_source(BatchSource source) { state_->batch_source = std::move(source); }
void MixedExpertCache::set_async_batch_source(AsyncBatchSource source) { state_->async_batch_source = std::move(source); }
void MixedExpertCache::set_loader_miss_pipeline(bool enabled) { state_->pipeline_loader_misses = enabled && !state_->repack_pool_unavailable; }
void MixedExpertCache::set_tiled_experts(bool enabled) { state_->tiled_experts = enabled; }
void MixedExpertCache::set_adaptive_heat(bool enabled) {
    auto & s = *state_; if (enabled && s.policy.layers != s.layers) s.policy.init(s.layers, s.experts); s.adaptive_heat = enabled;
}
void MixedExpertCache::set_expert_layouts(int layer, int projection, std::shared_ptr<const std::vector<uint8_t>> layouts) {
    auto & s = *state_;
    if (layer < 0 || layer >= s.layers || projection < 0 || projection > 2 || !layouts || int(layouts->size()) != s.experts)
        throw std::invalid_argument("mixed cache: expert layouts need one entry per expert of a layer's projection");
    if (s.banks.count(layer)) throw std::logic_error("mixed cache: expert layouts must be set before the layer's first bank");
    s.expert_layouts.resize(size_t(s.layers));
    s.expert_layouts[size_t(layer)][size_t(projection)] = std::move(layouts);
}
void MixedExpertCache::set_sized_slots(int layer, std::shared_ptr<const SizedSlots> slots) {
    auto & s = *state_;
    if (layer < 0 || layer >= s.layers || !slots || slots->experts_count() != s.experts)
        throw std::invalid_argument("mixed cache: slot sizes need one entry per expert of a layer");
    if (s.saved_piece.count(layer)) throw std::logic_error("mixed cache: slot sizes must be set before the layer's first bank");
    s.sized_slots.resize(size_t(s.layers)); s.sized_room.resize(size_t(s.layers));
    s.sized_room[size_t(layer)] = {};
    s.sized_slots[size_t(layer)] = std::move(slots);
}
size_t MixedExpertCache::fit_prefix(int layer, const std::vector<int> & ids, size_t first, size_t count, int slots) {
    auto & s = *state_;
    count = first < ids.size() ? std::min(count, ids.size() - first) : 0;
    const auto own = layer >= 0 && layer < s.layers ? s.sized(layer) : nullptr;
    if (!own || count <= size_t(own->at_once())) return count;
    const int cap = slots > 0 ? slots : s.banks.count(layer) ? s.banks.at(layer)->cap : plan_slots(layer);
    if (cap >= s.experts) return count;
    std::vector<int> uniq; std::vector<size_t> pos;  // distinct experts and where each first appears
    for (size_t i = 0; i < count; ++i)
        if (std::find(uniq.begin(), uniq.end(), ids[first + i]) == uniq.end()) { uniq.push_back(ids[first + i]); pos.push_back(i); }
    const auto at = own->place(own->table(cap), uniq);
    for (size_t i = 0; i < at.size(); ++i) if (at[i] < 0) return pos[i];
    return count;
}
bool MixedExpertCache::fits_together(int layer, const std::vector<int> & ids, int slots) {
    auto & s = *state_;
    const auto own = layer >= 0 && layer < s.layers ? s.sized(layer) : nullptr;
    if (!own || ids.size() <= size_t(own->sure())) return true;
    const int cap = slots > 0 ? slots : s.banks.count(layer) ? s.banks.at(layer)->cap : plan_slots(layer);
    if (cap >= s.experts) return true;
    auto & room = s.sized_room[size_t(layer)];
    if (room.first != cap) room = {cap, own->room(cap)};
    return room.second.empty() ? fit_prefix(layer, ids, 0, ids.size(), cap) == ids.size() : own->together(room.second, ids);
}
int MixedExpertCache::sure_slots(int layer) {
    const int n = plan_slots(layer);  // no bank yet: the slots it gets in the memory free now, which prepare then builds
    const auto own = layer >= 0 && layer < state_->layers ? state_->sized(layer) : nullptr;
    return own && n < state_->experts ? std::min(n, own->sure()) : n;
}
int MixedExpertCache::least_slots() const {
    const auto & s = *state_;
    bool every = true; for (int l = 0; l < s.layers; ++l) every = every && (!has_layout(l) || s.banks.count(l));
    int least = s.experts;
    for (int l = 0; l < s.layers; ++l) if (has_layout(l)) {
        const auto own = s.sized(l); const int cap = slots(l);
        least = std::min(least, least_bank_slots(every, cap, s.layer_floor.empty() ? cap : s.layer_floor[size_t(l)], own ? own->sure() : 0, s.experts));
    }
    return least;
}
std::vector<int> MixedExpertCache::fit_subset(int layer, const std::vector<int> & ids, bool empty_only) {
    auto & s = *state_;
    const auto own = layer >= 0 && layer < s.layers ? s.sized(layer) : nullptr;
    if (!own || ids.empty()) return ids;
    const auto it = s.banks.find(layer);
    const int cap = it != s.banks.end() ? it->second->cap : plan_slots(layer);
    const auto at = own->place(own->table(cap), ids, {}, empty_only && it != s.banks.end() ? it->second->occupied() : std::vector<uint8_t>{});
    std::vector<int> out;
    for (size_t i = 0; i < ids.size(); ++i) if (at[i] >= 0) out.push_back(ids[i]);
    return out;
}
void MixedExpertCache::State::populate_prefill_admit_mask(int layer, const std::vector<int> & tc,
                                                          const std::vector<int> & tot,
                                                          const std::vector<float> & proj,
                                                          int cap, bool borrowed, bool incremental,
                                                          const std::vector<uint8_t> * skip_mask) {
    auto & s = *this;
    if (!s.tier || !s.tier->frequency_admission() || !s.tier->has_layer(layer)) return;
    if (int(s.prefill_admit_mask.size()) != s.layers) {
        s.prefill_admit_mask.assign(size_t(s.layers), {});
        s.prefill_admit_rem.assign(size_t(s.layers), 0);
    }
    auto & mask = s.prefill_admit_mask[size_t(layer)];
    mask.assign(size_t(s.experts), 0);
    const size_t n_exp = std::min<size_t>(size_t(s.experts), tot.size());
    const int share = s.tier->layer_blocks_share(layer);
    const bool use_proj = proj.size() == size_t(s.experts);
    std::vector<int> cands;
    cands.reserve(n_exp);
    for (size_t e = 0; e < n_exp; ++e) {
        if (tot[e] > 0) cands.push_back(int(e));
    }
    // Match ds41_plan_prefill_lots priority order exactly: projected score desc, tail desc, total desc, ID asc.
    std::sort(cands.begin(), cands.end(), [&](int a, int b) {
        if (use_proj && proj[size_t(a)] != proj[size_t(b)]) return proj[size_t(a)] > proj[size_t(b)];
        const int ta = size_t(a) < tc.size() ? tc[size_t(a)] : 0;
        const int tb = size_t(b) < tc.size() ? tc[size_t(b)] : 0;
        if (ta != tb) return ta > tb;
        if (tot[size_t(a)] != tot[size_t(b)]) return tot[size_t(a)] > tot[size_t(b)];
        return a < b;
    });
    // Tag every active expert with non-zero mask (`kAdmitProtected` by default, overridden to
    // `kAdmitFree`/`kAdmitHotEvict`/`kAdmitOverflow` for admission candidates) so same-layer prefill
    // admission NEVER self-evicts an expert that is still needed by a later lot in this prefill window.
    for (int e : cands) mask[size_t(e)] = HostExpertTier::kAdmitProtected;
    auto is_vram_resident = [&](int e) {
        const auto it = s.banks.find(layer);
        if (it == s.banks.end()) return false;
        const auto & ids = it->second->ids;
        return std::find(ids.begin(), ids.end(), e) != ids.end();
    };
    auto skip_vram = [&](int e) {
        if (skip_mask && size_t(e) < skip_mask->size() && (*skip_mask)[size_t(e)] != 0u) return true;
        return !borrowed && !skip_mask && is_vram_resident(e);
    };
    if (!incremental) {
        const size_t vram_skip = (skip_mask || borrowed || cap <= 0) ? 0u : size_t(cap);
        const int max_ev = std::clamp(share / 4, 8, 48);
        s.prefill_admit_rem[size_t(layer)] = max_ev;
        int marked_ev = 0;
        int marked_primary = 0;
        for (size_t i = vram_skip; i < cands.size(); ++i) {
            const int e = cands[i];
            if (skip_vram(e)) continue;
            const bool in_tier = s.tier->peek(layer, e) >= 0;
            if (marked_primary < share) {
                ++marked_primary;  // already-held non-VRAM experts count toward this layer's primary quota
                if (in_tier) continue;
                const int c_tail = size_t(e) < tc.size() ? tc[size_t(e)] : 0;
                const int c_tot = tot[size_t(e)];
                if ((c_tot >= 4 || c_tail >= 1) && marked_ev < max_ev * 2) {
                    mask[size_t(e)] = HostExpertTier::kAdmitHotEvict;
                    ++marked_ev;
                } else {
                    mask[size_t(e)] = HostExpertTier::kAdmitFree;
                }
            } else if (!in_tier) {
                mask[size_t(e)] = HostExpertTier::kAdmitOverflow;
            }
        }
    } else {
        const int max_ev = std::clamp(share / 8, 8, 24);
        s.prefill_admit_rem[size_t(layer)] = max_ev;
        int marked_ev = 0;
        int marked_free = 0;
        for (int e : cands) {
            if (skip_vram(e) || is_vram_resident(e)) continue;
            if (s.tier->peek(layer, e) >= 0) {
                if (marked_free < share) ++marked_free;
                continue;
            }
            const int c_tail = size_t(e) < tc.size() ? tc[size_t(e)] : 0;
            const int c_tot = tot[size_t(e)];
            if ((c_tail >= 2 || c_tot >= 4) && marked_ev < max_ev * 2) {
                mask[size_t(e)] = HostExpertTier::kAdmitHotEvict;
                ++marked_ev;
            } else if (marked_free < share) {
                mask[size_t(e)] = HostExpertTier::kAdmitFree;
                ++marked_free;
            } else {
                mask[size_t(e)] = HostExpertTier::kAdmitOverflow;
            }
        }
    }
}

std::vector<float> MixedExpertCache::begin_prefill_window(int layer, const std::vector<int> & tc, const std::vector<int> & tot, int cap, bool borrowed, bool incremental) {
    std::vector<float> proj = state_->adaptive_heat
        ? state_->policy.begin_prefill_window(layer, tc, tot, cap, borrowed, incremental)
        : std::vector<float>{};
    if (layer >= 0 && layer < state_->layers) {
        // Advance per-layer decay clock once per prefill window (matching 1 forward pass, not N lots).
        ++state_->layer_uses[size_t(layer)];
        if (state_->tier && state_->tier->frequency_admission() && state_->tier->has_layer(layer)) {
            const size_t n_exp = std::min<size_t>(size_t(state_->experts), tot.size());
            for (size_t e = 0; e < n_exp; ++e) {
                const int c_tot = tot[e];
                if (c_tot <= 0) continue;
                const int c_tail = e < tc.size() ? tc[e] : 0;
                uint16_t w = 0;
                if (!incremental) {
                    if (c_tot >= 4) w = uint16_t(std::min(4, c_tot / 4));
                    if (c_tail >= 1 && w < 2) w = uint16_t(w + 1);
                } else {
                    if (c_tail >= 2) w = uint16_t(std::min(4, 1 + c_tail / 2));
                    else if (c_tot >= 4) w = uint16_t(std::min(4, std::min(3, c_tot / 4) + (c_tail >= 1 ? 1 : 0)));
                }
                if (w > 0) state_->tier->credit(layer, int(e), w);
            }
            state_->populate_prefill_admit_mask(layer, tc, tot, proj, cap, borrowed, incremental, nullptr);
        }
    }
    return proj;
}
void MixedExpertCache::refine_prefill_admit_mask(int layer, const std::vector<int> & tc, const std::vector<int> & tot,
                                                 const std::vector<float> & proj,
                                                 const std::vector<uint8_t> & skip_mask,
                                                 bool borrowed, bool incremental) {
    if (layer < 0 || layer >= state_->layers) return;
    state_->populate_prefill_admit_mask(layer, tc, tot, proj, /*cap=*/0, borrowed, incremental, &skip_mask);
}
void MixedExpertCache::set_staged_misses(bool enabled) {
    auto & s = *state_; checked(cudaStreamSynchronize(s.stream));
    if (s.miss_stream) checked(cudaStreamSynchronize(s.miss_stream));
    s.staged_misses = enabled;
}
bool MixedExpertCache::split() const { return state_->miss_stream != nullptr; }
bool MixedExpertCache::split_bank_layout_misses() const {
    return split() && ((state_->registered && state_->prepacked) || state_->staged_misses);
}
const std::vector<uint8_t> & MixedExpertCache::last_missed() const { return state_->missed; }
void MixedExpertCache::wait_misses() { state_->wait_misses_impl(); }
uint64_t MixedExpertCache::prefetched() const { return state_->prefetch_count; }
uint64_t MixedExpertCache::prefetch_used() const { return state_->prefetch_used; }
void MixedExpertCache::set_prepacked(Prepacked p, bool registered) { state_->prepacked = std::move(p); state_->registered = registered; }
void MixedExpertCache::set_host_tier(HostExpertTier * tier, bool prefetch, bool copy_back, bool scan_bypass, bool decode_exclusive) {
    auto & s = *state_;
    if (s.tier && (s.tier->cpu_lane_fetch_active() || s.tier->read_into_active()))
        throw std::logic_error("mixed cache: cannot replace host tier during active async fetch");
    cudaError_t err = cudaSuccess;
    auto record = [&](cudaError_t e) { if (err == cudaSuccess && e != cudaSuccess) err = e; };
    if (s.drip_flying && s.drip) record(cudaStreamSynchronize(s.drip));
    s.drip_flying = false;
    s.drip_unmark();
    if (s.tier || !s.tier_evs.empty() || s.scratch_done_valid[0] || s.scratch_done_valid[1]) {
        record(cudaStreamSynchronize(s.stream));
        if (s.miss_stream) record(cudaStreamSynchronize(s.miss_stream));
        if (s.tier && err == cudaSuccess) s.tier->complete(s.tier->mark() + 1);
    }
    s.tier_clear_evs();
    if (s.down_trans_used && s.down_trans_ev) {
        record(cudaEventSynchronize(s.down_trans_ev));
        s.down_trans_used = false;
    }
    if (err != cudaSuccess) tier = nullptr;
    if (!tier) {
        s.scratch_done_valid[0] = s.scratch_done_valid[1] = false;
        s.scratch_has_layout = false;
        s.prepacked = nullptr;
    } else {
        s.prepacked = [tier](int layer, int id) -> const char * { return tier->find(layer, id); };
    }
    if (tier && prefetch && s.tier_down_col_major)
        throw std::invalid_argument("mixed cache: down_col_major is incompatible with tier prefetch");
    s.registered = tier != nullptr;
    s.tier = tier;
    s.tier_prefetch = tier && prefetch;
    s.tier_copy_back = tier && copy_back;
    s.tier_scan_bypass = tier && scan_bypass;
    s.tier_decode_exclusive = tier && decode_exclusive;
    s.prefill_admit_mask.clear();
    s.prefill_admit_rem.clear();
    checked(err);
}
void MixedExpertCache::set_host_tier_down_col_major(bool enabled) {
    auto & s = *state_;
    if (enabled && s.tier && (s.tier_prefetch || !s.registered))
        throw std::invalid_argument("mixed cache: down_col_major requires registered demand-only host tier");
    if (s.drip_flying && s.drip) checked(cudaStreamSynchronize(s.drip));
    if (s.miss_stream) checked(cudaStreamSynchronize(s.miss_stream));
    checked(cudaStreamSynchronize(s.stream));
    s.down_trans_used = false;
    s.tier_down_col_major = enabled;
    if (enabled) {
        size_t max_need = 0;
        for (const auto & kv : s.banks) {
            if (s.layer_down_col_major(*kv.second))
                max_need = std::max(max_need, kv.second->stride[2] + kv.second->aux_stride[2]);
        }
        for (const auto & kv : s.saved_piece) {
            const auto st_it = s.saved_type.find(kv.first);
            if (st_it != s.saved_type.end() &&
                s.layer_down_col_major_layout(kv.first, kv.second[4], kv.second[5], st_it->second[2])) {
                max_need = std::max(max_need, kv.second[4] + kv.second[5]);
            }
        }
        if (max_need > 0) (void) s.ensure_down_trans_buf(max_need, /*allow_fail=*/true);
    }
}
HostExpertTier * MixedExpertCache::host_tier() const { return state_->tier; }
bool MixedExpertCache::scan_bypass() const { return state_->tier != nullptr && state_->tier_scan_bypass; }
bool MixedExpertCache::decode_exclusive() const { return state_->tier != nullptr && state_->tier_decode_exclusive; }
void MixedExpertCache::tier_before(cudaStream_t other) {
    auto & s = *state_; if (!s.tier) return;
    if (!s.order_ev) checked(cudaEventCreateWithFlags(&s.order_ev, cudaEventDisableTiming));
    checked(cudaEventRecord(s.order_ev, s.miss_stream ? s.miss_stream : s.stream)); checked(cudaStreamWaitEvent(other, s.order_ev, 0));
    if (s.drip_flying && s.drip_done) checked(cudaStreamWaitEvent(other, s.drip_done, 0));
}
void MixedExpertCache::tier_after(cudaEvent_t done) {
    auto & s = *state_; if (!s.tier) return;
    checked(cudaStreamWaitEvent(s.miss_stream ? s.miss_stream : s.stream, done, 0));
    s.tier_epoch();  // the read is over with these copies: its blocks may be given back or used again after them
}
Mat MixedExpertCache::gate() const { if (state_->active < 0) throw std::logic_error("mixed cache: no active bank"); return state_->view(*state_->banks.at(state_->active), 0); }
Mat MixedExpertCache::up() const { if (state_->active < 0) throw std::logic_error("mixed cache: no active bank"); return state_->view(*state_->banks.at(state_->active), 1); }
Mat MixedExpertCache::down() const { if (state_->active < 0) throw std::logic_error("mixed cache: no active bank"); return state_->view(*state_->banks.at(state_->active), 2); }
ExpertCacheStats MixedExpertCache::stats() const {
    const auto & s = *state_; auto c = s.counters;
    const auto & q = s.queue.stats();
    c.pf_queued = q.pushed; c.pf_started = q.started; c.pf_expired = q.expired; c.pf_promoted = q.promoted; c.pf_shared = q.shared;
    if (s.park) c.late_pickups = s.park->stats().late_hits;
    return c;
}
void MixedExpertCache::dump_link(std::FILE * out, const char * why) const { state_->trace.dump(out, why); }
size_t MixedExpertCache::peak_device_bytes() const { return state_->peak; }
int MixedExpertCache::slots() const { auto & s = *state_; return s.layer_cap.empty() ? s.capacity : *std::max_element(s.layer_cap.begin(), s.layer_cap.end()); }
int MixedExpertCache::slots(int layer) const {
    const auto & s = *state_;
    const auto it = s.banks.find(layer);
    return it == s.banks.end() ? s.cap_of(layer) : it->second->cap;
}
void MixedExpertCache::set_layer_tiers(const std::vector<int> & floor, size_t keep_bytes) {
    auto & s = *state_; s.tier_keep = keep_bytes;
    if (int(floor.size()) != s.layers) throw std::invalid_argument("mixed cache: slot tiers need one floor per layer");
    if (s.layer_cap.empty()) s.layer_cap.assign(size_t(s.layers), s.capacity);
    s.layer_target = s.layer_cap; s.layer_floor = floor; s.layer_plan = s.layer_target;
    for (int l = 0; l < s.layers; ++l) s.layer_floor[size_t(l)] = std::clamp(floor[size_t(l)], 1, s.layer_target[size_t(l)]);
}
void MixedExpertCache::set_build_keep(size_t bytes) noexcept { state_->build_keep = bytes; }
int MixedExpertCache::plan_slots(int layer) {
    auto & s = *state_;
    if (const auto it = s.banks.find(layer); it != s.banks.end()) return it->second->cap;
    if (s.planned.empty()) s.planned.resize(size_t(s.layers));
    s.choose_cap(layer);
    s.planned[size_t(layer)] = 1;
    return s.cap_of(layer);
}
void MixedExpertCache::unplan_slots(int layer) noexcept {
    auto & s = *state_;
    if (layer < 0 || layer >= s.layers) return;
    if (size_t(layer) < s.planned.size()) s.planned[size_t(layer)] = 0;
    if (!s.banks.count(layer) && !s.layer_cap.empty() && size_t(layer) < s.layer_target.size())
        s.layer_cap[size_t(layer)] = s.layer_target[size_t(layer)];
}
void MixedExpertCache::rollback_refill(int layer) noexcept {
    (void) cudaGetLastError();
    auto & s = *state_;
    if (const auto it = s.banks.find(layer); it != s.banks.end()) {
        try { s.wait_misses_impl(); } catch (...) { (void) cudaGetLastError(); }
        try { s.drip_quiesce(); } catch (...) { (void) cudaGetLastError(); }
        try { s.restore_bank_host_tier(layer, *it->second); } catch (...) {}
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        for (int id : it->second->ids) if (id >= 0) ++s.counters.evictions;
        s.refill_queue.erase(layer);
        if (s.active == layer) s.active = -1;
        ++s.counters.bank_drops;
        it->second->synced = true;
        s.banks.erase(it);
    }
    unplan_slots(layer);
}
int MixedExpertCache::temporary_bank_slots(int layer, int max_slots) const {
    const auto & s = *state_;
    const int target = s.layer_target.empty() ? s.cap_of(layer) : s.layer_target[size_t(layer)];
    return std::clamp(max_slots, 1, target);
}
namespace {
void refill_released_bank(MixedExpertCache & cache, HostExpertTier * tier, int l, std::vector<int> held) {
    held = cache.fit_subset(l, held);
    if (held.empty()) return;
    size_t seed_n = held.size();
    if (tier) {
        const int act = tier->class_active_blocks(l);
        if (act > 0 && seed_n > size_t(act)) seed_n = size_t(act);
    }
    std::vector<int> seed(held.begin(), held.begin() + ptrdiff_t(seed_n));
    (void) cache.prepare(l, seed);
    cache.wait_misses();
    if (seed_n < held.size()) {
        cache.queue_refill(l, std::vector<int>(held.begin() + ptrdiff_t(seed_n), held.end()));
    }
}
void chunked_prepare(MixedExpertCache & cache, HostExpertTier * tier, int l, const std::vector<int> & ids) {
    if (ids.empty()) return;
    size_t step = ids.size();
    if (tier) {
        const int act = tier->class_active_blocks(l);
        if (act > 0 && step > size_t(act)) step = size_t(act);
    }
    for (size_t off = 0; off < ids.size(); off += step) {
        const size_t count = std::min(step, ids.size() - off);
        std::vector<int> batch(ids.begin() + ptrdiff_t(off), ids.begin() + ptrdiff_t(off + count));
        (void) cache.prepare(l, batch);
        cache.wait_misses();
    }
}
}  // namespace

void MixedExpertCache::set_background_fill(bool on) { state_->background_fill = on; }

bool MixedExpertCache::needs_regrow() const { return needs_regrow(0, {}); }

bool MixedExpertCache::needs_regrow(size_t keep_free, const std::vector<int> & skip_layers) const { return needs_regrow(keep_free, skip_layers, 0); }

bool MixedExpertCache::needs_regrow(size_t keep_free, const std::vector<int> & skip_layers, size_t releasable) const {
    const auto & s = *state_;
    if (s.layer_target.empty() && s.layer_plan.empty() && s.capacity <= 0) return false;
    auto is_skipped = [&](int l) {
        return std::find(skip_layers.begin(), skip_layers.end(), l) != skip_layers.end();
    };
    size_t fr = 0;
    bool have_fr = false;
    auto free_now = [&] {
        if (!have_fr) { fr = driver_free_bytes(); fr += std::min(releasable, SIZE_MAX - fr); have_fr = true; }
        return fr;
    };
    for (int l = 0; l < s.layers; ++l) {
        if (is_skipped(l)) continue;
        const int target = s.regrow_target(l);
        if (target <= 0) continue;
        const auto it = s.banks.find(l);
        if (it != s.banks.end()) {
            const State::Bank & b = *it->second;
            if (b.temporary) continue;
            if (b.cap < target) {
                if (s.grow_bank_fits(l, b.cap, target, keep_free, free_now())) return true;
                continue;
            }
            if (target >= s.experts && !s.background_fill && !s.refill_queue.count(l)) {
                for (int e = 0; e < s.experts; ++e) if (!resident(l, e)) return true;
            }
            continue;
        }
        if (target >= s.experts && !s.background_fill && has_layout(l)) {
            if (s.missing_bank_fits(l, target, keep_free, free_now())) return true;
        } else {
            const bool cap_low = l < int(s.layer_cap.size()) && s.layer_cap[size_t(l)] < target;
            const bool tgt_low = l < int(s.layer_target.size()) && s.layer_target[size_t(l)] < target;
            if (cap_low || tgt_low) return true;
        }
    }
    return false;
}

int MixedExpertCache::regrow(size_t keep_free) { return regrow(keep_free, {}); }

int MixedExpertCache::regrow(size_t keep_free, const std::vector<int> & skip_layers) {
    auto & s = *state_;
    if (s.layer_target.empty() && s.layer_plan.empty() && s.capacity <= 0) return 0;
    if (s.layer_cap.empty() || int(s.layer_cap.size()) != s.layers) s.layer_cap.assign(size_t(s.layers), s.capacity);
    // the targets go back to the plan: a shrink_to_free for an earlier request's state (a kept K/V grown for a longer
    // prompt) lowered them, and every later short request then ran on the smaller banks with the memory left free
    // (RTX 3090, 32K then 128K: 12.0 of 15.8 GB of banks and ~3.7 GB free for every short row after it)
    if (!s.layer_target.empty() && !s.layer_plan.empty()) s.layer_target = s.layer_plan;
    auto is_skipped = [&](int l) {
        return std::find(skip_layers.begin(), skip_layers.end(), l) != skip_layers.end();
    };
    bool quiesced = false;
    auto quiesce = [&] {
        if (!quiesced) {
            s.drip_quiesce();
            quiesced = true;
        }
    };
    int n = 0;
    auto fill_missing = [&](int l, int target) {
        if (target < s.experts || s.background_fill || s.refill_queue.count(l)) return false;
        const auto bank_it = s.banks.find(l);
        if (bank_it == s.banks.end() || bank_it->second->temporary || bank_it->second->cap < s.experts) return false;
        std::vector<int> missing;
        for (int e = 0; e < s.experts; ++e) if (!resident(l, e)) missing.push_back(e);
        if (missing.empty()) return false;
        quiesce();
        chunked_prepare(*this, s.tier, l, missing);
        return true;
    };
    // a bank below its target is rebuilt at the target now, with the experts it held: releasing it for a later prepare
    // let the bank refill take the freed memory first, and decode then built those layers' banks by evicting others
    for (int l = 0; l < s.layers; ++l) {
        if (is_skipped(l)) continue;
        const int target = s.regrow_target(l);
        if (target <= 0) continue;
        const auto it = s.banks.find(l);
        if (it == s.banks.end()) {
            if (target >= s.experts && !s.background_fill && has_layout(l)) {
                const size_t fr = driver_free_bytes();
                if (s.missing_bank_fits(l, target, keep_free, fr)) {
                    quiesce();
                    s.layer_cap[size_t(l)] = target;
                    if (s.planned.size() != size_t(s.layers)) s.planned.assign(size_t(s.layers), 0);
                    s.planned[size_t(l)] = 1;
                    std::vector<int> all_ids(size_t(s.experts));
                    for (int e = 0; e < s.experts; ++e) all_ids[size_t(e)] = e;
                    chunked_prepare(*this, s.tier, l, all_ids);
                    ++n;
                }
            } else {
                s.layer_cap[size_t(l)] = target;
                if (l < int(s.planned.size())) s.planned[size_t(l)] = 0;
            }
            continue;
        }
        if (it->second->temporary) continue;
        if (it->second->cap >= target) {
            if (fill_missing(l, target)) ++n;
            continue;
        }
        const size_t fr = driver_free_bytes();
        if (!s.grow_bank_fits(l, it->second->cap, target, keep_free, fr)) continue;
        quiesce();
        std::vector<int> held;
        for (int id : it->second->ids) if (id >= 0) held.push_back(id);
        const int was = s.layer_cap[size_t(l)]; ++n;
        s.layer_cap[size_t(l)] = target;
        if (!s.rebuild_in_place(l, held, std::min(keep_free, size_t(64) << 20))) {
            s.layer_cap[size_t(l)] = was; release_bank(l); s.layer_cap[size_t(l)] = target;
            if (s.planned.size() != size_t(s.layers)) s.planned.assign(size_t(s.layers), 0);
            s.planned[size_t(l)] = 1;  // built at the target, not sized again by choose_cap
            if (target >= s.experts) chunked_prepare(*this, s.tier, l, held);
            else refill_released_bank(*this, s.tier, l, held);
        }
        (void) fill_missing(l, target);
    }
    return n;
}
int MixedExpertCache::shrink_to_free(size_t need, int floor_slots, bool preserve_full) {
    auto & s = *state_; s.drip_quiesce();
    if (s.layer_cap.empty()) s.layer_cap.assign(size_t(s.layers), s.capacity);
    std::vector<int> caps(size_t(s.layers)), floor(size_t(s.layers), std::max(1, floor_slots)); std::vector<LayerBankBytes> sb(size_t(s.layers));
    for (int l = 0; l < s.layers; ++l) {
        const auto it = s.banks.find(l);
        caps[size_t(l)] = it != s.banks.end() ? it->second->cap : s.cap_of(l); if (it != s.banks.end()) sb[size_t(l)] = s.bank_cost(l);
    }
    const auto next = preserve_full ? tqllm::shrink_waterfill_caps(caps, floor, sb, need)
                                    : tqllm::shrink_caps(caps, floor, sb, need);
    int n = 0;
    for (int l = 0; l < s.layers; ++l) {
        if (next[size_t(l)] >= caps[size_t(l)]) continue;
        const auto it = s.banks.find(l);
        if (it == s.banks.end()) continue;  // Rebuilding a previous bank can evict a later one.
        std::vector<int> held; for (int id : it->second->ids) if (id >= 0) held.push_back(id);
        const uint64_t * fq = s.frequency.data() + size_t(l) * s.experts;  // the most-used experts stay
        std::stable_sort(held.begin(), held.end(), [&](int a, int b) { return fq[a] > fq[b]; });
        if (!s.sized(l) && int(held.size()) > next[size_t(l)]) held.resize(size_t(next[size_t(l)]));  // sized: the slots choose
        const int was = s.layer_cap[size_t(l)]; ++n;
        s.layer_cap[size_t(l)] = next[size_t(l)];
        if (!s.layer_target.empty()) s.layer_target[size_t(l)] = std::min(s.layer_target[size_t(l)], next[size_t(l)]);
        if (s.rebuild_in_place(l, held, size_t(64) << 20)) continue;
        s.layer_cap[size_t(l)] = was; release_bank(l); s.layer_cap[size_t(l)] = next[size_t(l)];
        if (s.planned.size() != size_t(s.layers)) s.planned.assign(size_t(s.layers), 0);
        s.planned[size_t(l)] = 1;  // built at this size, not sized again by choose_cap
        refill_released_bank(*this, s.tier, l, held);
    }
    return n;
}
void MixedExpertCache::cap_unbuilt_layers(const std::vector<int> & caps) {
    auto & s = *state_;
    if (int(caps.size()) != s.layers) throw std::invalid_argument("mixed cache: unbuilt caps need one count per layer");
    if (s.layer_cap.empty()) s.layer_cap.assign(size_t(s.layers), s.capacity);
    for (int l = 0; l < s.layers; ++l) {
        if (s.banks.count(l)) continue;
        const int hi_c = !s.layer_plan.empty() ? s.layer_plan[size_t(l)] : s.experts;
        const int c = std::clamp(caps[size_t(l)], 1, hi_c);
        s.layer_cap[size_t(l)] = std::min(s.layer_cap[size_t(l)], c);
        if (!s.layer_target.empty()) s.layer_target[size_t(l)] = std::min(s.layer_target[size_t(l)], c);
        if (l < int(s.planned.size())) s.planned[size_t(l)] = 0;
    }
}
int MixedExpertCache::grow_into(size_t keep_free, int max_slots) {
    auto & s = *state_; s.drip_quiesce();
    if (s.layer_cap.empty()) s.layer_cap.assign(size_t(s.layers), s.capacity);  // uniform slots: the per-layer caps start equal
    size_t per = 0; for (const auto & [l, b] : s.banks) per += s.slot_bytes(l);  // one more slot in every banked layer
    const size_t fr = driver_free_bytes();
    if (!per || fr <= keep_free) return 0;
    const int add = int((fr - keep_free) / per);
    int n = 0;
    for (int l = 0; l < s.layers && add > 0; ++l) {
        const auto it = s.banks.find(l); if (it == s.banks.end()) continue;
        const int cur = it->second->cap, cap = std::min({cur + add, max_slots, s.experts});
        if (cap <= cur) continue;
        std::vector<int> want; std::vector<char> in(size_t(s.experts), 0);
        for (int id : it->second->ids) if (id >= 0) { want.push_back(id); in[size_t(id)] = 1; }
        const std::vector<int> held = want;
        std::vector<int> order(size_t(s.experts)); for (int e = 0; e < s.experts; ++e) order[size_t(e)] = e;
        const uint64_t * fq = s.frequency.data() + size_t(l) * s.experts;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return fq[a] > fq[b]; });
        for (int e : order) { if (int(want.size()) >= cap) break; if (!in[size_t(e)] && fq[e] > 0) { want.push_back(e); in[size_t(e)] = 1; } }
        const int was = s.layer_cap[size_t(l)]; ++n;
        s.layer_cap[size_t(l)] = cap;
        if (s.rebuild_in_place(l, held, std::min(keep_free, size_t(64) << 20))) {  // the held experts copied on the device; only the new ones come from the host
            const std::vector<int> extra = fit_subset(l, std::vector<int>(want.begin() + std::ptrdiff_t(held.size()), want.end()), /*empty_only=*/true);
            if (!extra.empty()) { (void) prepare(l, extra); wait_misses(); }
            continue;
        }
        s.layer_cap[size_t(l)] = was; release_bank(l); s.layer_cap[size_t(l)] = cap;
        if (s.planned.size() != size_t(s.layers)) s.planned.assign(size_t(s.layers), 0);
        s.planned[size_t(l)] = 1;  // built at this size, not sized again by choose_cap
        want = fit_subset(l, want);
        if (!want.empty()) { (void) prepare(l, want); wait_misses(); }
    }
    return n;
}
size_t MixedExpertCache::device_staging_bytes() const { return state_->device_staging ? state_->device_staging_bytes : 0; }
int MixedExpertCache::experts() const { return state_->experts; }
int MixedExpertCache::layers() const { return state_->layers; }
bool MixedExpertCache::bank_ready(int layer) const { return state_->banks.count(layer) != 0; }
uint64_t MixedExpertCache::bank_gen(int layer) const {
    const auto & s = *state_;
    return (layer >= 0 && size_t(layer) < s.layer_gen.size()) ? s.layer_gen[size_t(layer)] : 0;
}
LayerBankBytes MixedExpertCache::layer_bank_bytes(int layer) const { return state_->bank_cost(layer); }
MixedExpertCache::BankLayout MixedExpertCache::bank_layout(int layer) const {
    auto & s = *state_;
    if (!s.banks.count(layer)) {  // evicted: the remembered layout, no device pointers
        BankLayout l; const auto & sp = s.saved_piece.at(layer);
        for (int i = 0; i < 6; ++i) { l.piece[i] = sp[size_t(i)]; l.block += sp[size_t(i)]; }
        if (!s.prepacked) return l;
        if (s.tier) { l.host_tier = true; return l; }
        l.src0 = s.prepacked(layer, 0);
        if (!l.src0 || s.prepacked(layer, 1) != l.src0 + l.block) throw std::logic_error("mixed cache: prepacked blocks are not contiguous in the bank layout");
        return l;
    }
    const auto & b = *s.banks.at(layer);
    BankLayout l; int k = 0;
    for (int p = 0; p < 3; ++p) {
        l.dst[k] = static_cast<char *>(const_cast<void *>(b.matrices[p].p)); l.piece[k] = b.stride[p]; ++k;
        l.dst[k] = b.aux_stride[p] ? static_cast<char *>(const_cast<void *>(b.matrices[p].aux)) : nullptr; l.piece[k] = b.aux_stride[p]; ++k;
    }
    for (int i = 0; i < 6; ++i) l.block += l.piece[i];
    if (!s.prepacked) return l;  // sizes only
    if (s.tier) { l.host_tier = true; return l; }
    l.src0 = s.prepacked(layer, 0);
    if (!l.src0 || s.prepacked(layer, 1) != l.src0 + l.block) throw std::logic_error("mixed cache: prepacked blocks are not contiguous in the bank layout");
    return l;
}
MixedExpertCache::BankState MixedExpertCache::bank_state(int layer) const {
    auto & s = *state_; auto & b = *s.banks.at(layer);
    s.wait_misses_impl(); checked(cudaDeviceSynchronize()); b.pending = false;
    BankState st; st.ids = b.ids; st.ages = b.ages;
    st.freq.assign(s.frequency.begin() + size_t(layer) * s.experts, s.frequency.begin() + size_t(layer + 1) * s.experts);
    return st;
}
MixedExpertCache::RouteState MixedExpertCache::route_state(int layer) const {
    const auto &s = *state_;
    const auto it = s.banks.find(layer);
    const bool present = it != s.banks.end();
    const int cap = present ? it->second->cap : s.cap_of(layer);
    RouteState st{present ? it->second->ids : std::vector<int>(cap, -1),
                  present ? it->second->ages : std::vector<uint64_t>(cap, 0),
                  std::vector<ExpertRouteHistory>(s.experts),
                  present ? State::expert_bytes(*it->second) : 0, s.adaptive_heat || !host_coherent(), s.clock};
    for (int id = 0; id < s.experts; ++id) {
        const size_t k = size_t(layer) * s.experts + id;
        const uint32_t elapsed = s.layer_uses[layer] - s.heat_at[k];
        st.history[id] = {elapsed >= 256 ? 0.f : s.heat[k], uint8_t(std::min(elapsed, 255u)), s.frequency[k]};
    }
    return st;
}
void MixedExpertCache::bank_import(int layer, const BankState & st) {
    auto & s = *state_; s.drip_quiesce(); auto & b = *s.banks.at(layer);
    if (b.sized) for (size_t j = 0; j < st.ids.size() && j < size_t(b.cap); ++j)
        if (st.ids[j] >= 0 && !b.fits(int(j), st.ids[j])) throw std::invalid_argument("mixed cache: imported expert does not fit its slot");
    if (int(st.ids.size()) != b.cap || int(st.ages.size()) != b.cap || int(st.freq.size()) != s.experts)
        throw std::invalid_argument("mixed cache: imported bank state has the wrong shape");
    b.ids = st.ids; b.ages = st.ages; std::fill(b.speculative.begin(), b.speculative.end(), 0); std::fill(b.inflight.begin(), b.inflight.end(), 0); std::fill(b.pf_age.begin(), b.pf_age.end(), 0);
    std::copy(st.freq.begin(), st.freq.end(), s.frequency.begin() + size_t(layer) * s.experts);
}
Mat MixedExpertCache::bank_mat(int layer, int projection) const {
    const auto & s = *state_; const auto it = s.banks.find(layer);
    if (projection < 0 || projection > 2) throw std::out_of_range("mixed cache: invalid projection");
    return it != s.banks.end() ? s.view(*it->second, projection) : s.saved_mat.at(layer).at(size_t(projection));
}
bool MixedExpertCache::has_layout(int layer) const { return state_->saved_mat.count(layer) != 0; }
bool MixedExpertCache::probe_layer_layout(int layer, const std::array<uint32_t, 3> & types,
                                          const std::array<size_t, 3> & raw_bytes) {
    auto & s = *state_;
    if (layer < 0 || layer >= s.layers) throw std::out_of_range("mixed cache: invalid layer");
    if (s.sized(layer)) return false;
    if (const auto c = s.saved_cap.find(layer); c != s.saved_cap.end() && c->second > 0) return true;
    std::array<Mat, 3> probed_mat{};
    std::array<size_t, 6> probed_piece{};
    std::array<uint32_t, 3> probed_type{};
    for (int p = 0; p < 3; ++p) {
        if (p == 0 && types[0] == 0 && raw_bytes[0] == 0) continue;  // 2-matrix MoE (no gate)
        if (!s.probe_one_projection(layer, p, types[size_t(p)], raw_bytes[size_t(p)], /*allow_slot_layout=*/true,
                                    probed_mat[size_t(p)], probed_piece[size_t(2 * p)],
                                    probed_piece[size_t(2 * p + 1)]))
            return false;
        probed_type[size_t(p)] = types[size_t(p)];
    }
    s.saved_mat[layer] = probed_mat;
    s.saved_piece[layer] = probed_piece;
    s.saved_type[layer] = probed_type;
    s.saved_cap[layer] = 1;
    if (s.layer_down_col_major_layout(layer, probed_piece[4], probed_piece[5], probed_type[2]))
        (void) s.ensure_down_trans_buf(probed_piece[4] + probed_piece[5], /*allow_fail=*/true);
    return true;
}
void MixedExpertCache::reserve_staging(int min_cap) {
    auto & s = *state_; size_t need = 0;
    for (const auto & [l, b] : s.banks) { size_t e = 0; for (int p = 0; p < 3; ++p) e += b->stride[p] + b->aux_stride[p]; need = std::max(need, e * size_t(std::max(b->cap, min_cap))); }
    const bool grow_host = need > s.staging_bytes;
    const bool grow_alt = need > s.staging_alt_bytes;
    const bool grow_dev = s.prepacked && !s.registered && need > s.device_staging_bytes;
    if (!grow_host && !grow_alt && !grow_dev) return;
    checked(cudaStreamSynchronize(s.stream)); if (s.miss_stream) checked(cudaStreamSynchronize(s.miss_stream));
    if (grow_host) {
        if (s.staging) cudaFreeHost(s.staging);
        s.staging = nullptr; s.staging_bytes = 0;
        checked(pin_host(reinterpret_cast<void **>(&s.staging), need)); s.staging_bytes = need;
    }
    if (grow_alt) {
        if (s.staging_alt) cudaFreeHost(s.staging_alt);
        s.staging_alt = nullptr; s.staging_alt_bytes = 0;
        checked(pin_host(reinterpret_cast<void **>(&s.staging_alt), need)); s.staging_alt_bytes = need;
    }
    if (grow_dev) {
        if (s.device_staging) { cudaFree(s.device_staging); s.device_staging = nullptr; s.device_staging_bytes = 0; }
        checked(cudaMalloc(reinterpret_cast<void **>(&s.device_staging), need)); s.device_staging_bytes = need;
    }
}
std::vector<int> MixedExpertCache::evict_until_free(size_t want, int protect) {
    auto & s = *state_; std::vector<int> out;
    s.wait_misses_impl(); s.drip_quiesce(); checked(cudaDeviceSynchronize());  // no kernel or copy may still use a victim
    for (;;) {
        if (tqllm::device_free_bytes() >= want) break;
        auto victim = s.banks.end();
        for (auto it = s.banks.begin(); it != s.banks.end(); ++it)
            if (it->first != protect && (victim == s.banks.end() || it->second->touched < victim->second->touched)) victim = it;
        if (victim == s.banks.end()) break;
        for (int id : victim->second->ids) if (id >= 0) ++s.counters.evictions;
        if (s.active == victim->first) s.active = -1;
        out.push_back(victim->first); ++s.counters.bank_drops;
        victim->second->synced = true;
        s.banks.erase(victim);
    }
    return out;
}
std::vector<int> MixedExpertCache::banks_lru() const {
    auto & s = *state_; std::vector<std::pair<uint64_t, int>> v;
    for (const auto & [l, b] : s.banks) v.emplace_back(b->touched, l);
    std::sort(v.begin(), v.end());
    std::vector<int> out; for (const auto & p : v) out.push_back(p.second);
    return out;
}
size_t MixedExpertCache::bank_bytes(int layer) const {
    auto & s = *state_; const auto it = s.banks.find(layer); if (it == s.banks.end()) return 0;
    size_t b = 0; for (const auto & a : it->second->memory) b += a.bytes;
    return b;
}
void MixedExpertCache::release_bank(int layer) {
    auto & s = *state_; const auto it = s.banks.find(layer); if (it == s.banks.end()) return;
    s.wait_misses_impl();
    s.drip_quiesce();
    if (s.tier_copies_back() && !it->second->temporary) s.demote_bank(layer, *it->second);
    else {
        s.restore_bank_host_tier(layer, *it->second);
        checked(cudaDeviceSynchronize());  // no kernel or copy may still use the bank
    }
    for (int id : it->second->ids) if (id >= 0) ++s.counters.evictions;
    s.refill_queue.erase(layer);
    if (s.active == layer) s.active = -1;
    ++s.counters.bank_drops;
    it->second->synced = true;
    s.banks.erase(it);
}
void MixedExpertCache::commit_verify_heat(int layer, const int * committed_ids, size_t count, int n_committed) {
    auto & s = *state_;
    if (layer < 0 || layer >= s.layers) return;
    auto & vm = s.verify_misses[size_t(layer)];
    if (!committed_ids || count == 0 || n_committed <= 0) {
        vm.clear();
        return;
    }
    const auto it = s.banks.find(layer);
    if (it == s.banks.end()) {
        vm.clear();
        return;
    }
    auto & bank = *it->second;
    const bool use_adaptive = s.adaptive_heat;
    if (++s.gen == 0) { std::fill(s.mark.begin(), s.mark.end(), 0u); s.gen = 1; }
    std::vector<int> uniq;
    uniq.reserve(count);
    for (size_t idx = 0; idx < count; ++idx) {
        const int id = committed_ids[idx];
        if (id < 0 || id >= s.experts) continue;
        ++s.frequency[size_t(layer) * size_t(s.experts) + size_t(id)];
        if (s.mark[size_t(id)] != s.gen) {
            s.mark[size_t(id)] = s.gen;
            uniq.push_back(id);
        }
    }
    for (int j = 0; j < bank.cap; ++j) {
        const int e = bank.ids[size_t(j)];
        if (e >= 0 && s.mark[size_t(e)] == s.gen) bank.ages[size_t(j)] = ++s.clock;
    }
    for (int id : uniq) {
        const size_t k = size_t(layer) * size_t(s.experts) + size_t(id);
        s.heat[k] = s.heat_of(layer, id) + 1.f;
        s.heat_at[k] = s.layer_uses[size_t(layer)];
    }
    if (use_adaptive) {
        if (!vm.empty()) {
            bool any_committed_miss = false;
            for (int id : vm)
                if (id >= 0 && id < s.experts && s.mark[size_t(id)] == s.gen) { any_committed_miss = true; break; }
            if (any_committed_miss) s.policy.adapt_w_long(layer, bank.cap, uniq, n_committed);
        }
        const size_t per_tok = count / size_t(n_committed);
        if (per_tok > 0) {
            std::vector<int> tok_uniq;
            tok_uniq.reserve(per_tok + count % size_t(n_committed));
            for (int t = 0; t < n_committed; ++t) {
                s.policy.decay_layer(layer, ExpertHeatPolicy::kShortDecay, ExpertHeatPolicy::kLongDecay);
                tok_uniq.clear();
                const size_t beg = size_t(t) * per_tok;
                const size_t end = (t + 1 == n_committed) ? count : (beg + per_tok);
                for (size_t i = beg; i < end; ++i) {
                    const int id = committed_ids[i];
                    if (id >= 0 && id < s.experts && std::find(tok_uniq.begin(), tok_uniq.end(), id) == tok_uniq.end())
                        tok_uniq.push_back(id);
                }
                s.policy.credit_decode(layer, tok_uniq, 1.0f);
            }
        } else {
            s.policy.decay_layer(layer, ExpertHeatPolicy::kShortDecay, ExpertHeatPolicy::kLongDecay);
            s.policy.credit_decode(layer, uniq, 1.0f);
        }
    }
    vm.clear();
}

std::vector<int> MixedExpertCache::plan_cpu_lane_promotions(int layer, const std::vector<int> & cpu_miss_ids,
                                                            int n_tokens, bool defer_heat, bool has_gpu_hits,
                                                            int max_promote, bool require_in_tier,
                                                            std::vector<int> * async_promote,
                                                            float * async_promote_gain, bool require_empty_in_tier) {
    auto & s = *state_;
    std::vector<int> promote;
    if (async_promote) async_promote->clear();
    if (async_promote_gain) *async_promote_gain = 0.0f;
    if (layer < 0 || layer >= s.layers || cpu_miss_ids.empty()) return promote;
    const auto it = s.banks.find(layer);
    if (it == s.banks.end()) return cpu_miss_ids;  // bank not built yet: let GPU prepare() initialize it
    auto & bank = *it->second;
    (void) s.reap_ready(bank);

    // Deduplicate incoming CPU misses while preserving order.
    std::vector<int> uniq;
    uniq.reserve(cpu_miss_ids.size());
    for (int id : cpu_miss_ids) {
        if (id < 0 || id >= s.experts) continue;
        if (std::find(uniq.begin(), uniq.end(), id) == uniq.end()) uniq.push_back(id);
    }
    if (uniq.empty()) return promote;

    const bool use_adaptive = s.adaptive_heat && s.policy.layers > 0;

    // 1) Decide promotions BEFORE accounting so eagerly promoted IDs are accounted solely by the caller's prepare()
    //    (zero double-counting and zero double-decay). Full-bank async promotions stay in `stay_uniq` so they are
    //    accounted here and executed immediately on the CPU/scratch lane before background D2H+H2D runs after compute.
    int empty_slots = 0;
    for (int j = 0; j < bank.cap; ++j) empty_slots += (bank.ids[size_t(j)] < 0);
    if (empty_slots > 0) {
        int cap = empty_slots;
        const std::vector<int> * cands = &uniq;
        std::vector<int> ram_cands;
        if (s.tier && s.tier->has_layer(layer)) {
            if (const int ta = s.tier->class_active_blocks(layer); ta > 0)
                cap = std::min(cap, std::max(1, ta / (s.tier_copy_back ? 2 : 1)));
            if (require_empty_in_tier) {
                for (int id : uniq) if (s.tier->peek(layer, id) >= 0) ram_cands.push_back(id);
                cands = &ram_cands;
            }
        } else if (s.tier && require_empty_in_tier) {
            cands = &ram_cands;
        }
        promote = fit_subset(layer, *cands, /*empty_only=*/true);  // slots of their own size: only the ones an empty slot holds
        if (int(promote.size()) > cap) promote.resize(size_t(cap));
    }
    if ((empty_slots == 0 || (bank.sized && promote.empty())) && max_promote > 0 && use_adaptive) {
        const bool async_capable = s.async_promote_capable();
        // When the caller opted into non-blocking async promotion on an async-capable GPU, never downgrade
        // a still-pending bank to synchronous blocking `promote`: skip this layer until its drip finishes.
        if (!(async_promote && async_capable && bank.pending)) {
            // Full bank: promote at most `max_promote` genuinely hot RAM-resident candidates that beat the
            // coldest VRAM resident with hysteresis and recent decayed heat, keeping VRAM responsive across
            // topic shifts without stalling GPU on NVMe reads.
            // Slots of their own size: a candidate is weighed against the coldest resident whose slot holds it.
            const auto coldest_for = [&](int id) {
                float low = -1.0f;
                for (int j = 0; j < bank.cap; ++j) {
                    const int e = bank.ids[size_t(j)];
                    if (e < 0 || bank.dripping[size_t(j)] || (bank.sized && !bank.fits(j, id))) continue;
                    const float sc = s.policy.blended(layer, e);
                    if (low < 0.0f || sc < low) low = sc;
                }
                return low;  // negative: none
            };
            float min_vram = bank.sized ? -1.0f : coldest_for(-1);
            if (bank.sized || min_vram >= 0.0f) {
                std::vector<std::pair<float, int>> cands;
                for (int id : uniq) {
                    const float low = bank.sized ? coldest_for(id) : min_vram;
                    if (low < 0.0f) continue;
                    const float thresh = std::max(0.85f, low * 1.50f);
                    if (require_in_tier && s.tier && s.tier->peek(layer, id) < 0) continue;
                    const float recent_heat = s.heat_of(layer, id);
                    const float sc = s.policy.blended(layer, id);
                    if (recent_heat >= 1.2f && sc > thresh) cands.push_back({sc, id});
                }
                std::sort(cands.begin(), cands.end(), [](const auto & a, const auto & b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
                const bool use_async = (async_promote && async_capable);
                std::vector<int> & dst = use_async ? *async_promote : promote;
                for (size_t i = 0; i < cands.size() && int(dst.size()) < max_promote; ++i)
                    dst.push_back(cands[i].second);
                if (bank.sized && !dst.empty()) min_vram = coldest_for(cands[0].second);
                if (use_async && async_promote_gain && !dst.empty())
                    *async_promote_gain = cands[0].first / std::max(0.25f, min_vram);
            }
        }
    }

    auto is_promoted = [&](int id) {
        return std::find(promote.begin(), promote.end(), id) != promote.end();
    };
    std::vector<int> stay_uniq;
    stay_uniq.reserve(uniq.size());
    for (int id : uniq)
        if (!is_promoted(id)) stay_uniq.push_back(id);

    // 2) Account only for experts staying on the CPU lane (promoted IDs will be accounted by prepare()).
    const bool will_call_gpu = has_gpu_hits || !promote.empty();
    if (!will_call_gpu) {
        if (!s.layer_calls.empty()) ++s.layer_calls[size_t(layer)];
        ++s.layer_uses[size_t(layer)];
    }

    if (stay_uniq.empty()) return promote;

    if (defer_heat) {
        auto & vm = s.verify_misses[size_t(layer)];
        for (int id : stay_uniq) {
            if (std::find(vm.begin(), vm.end(), id) == vm.end()) vm.push_back(id);
        }
    } else {
        for (int id : cpu_miss_ids) {
            if (id >= 0 && id < s.experts && !is_promoted(id))
                ++s.frequency[size_t(layer) * size_t(s.experts) + size_t(id)];
        }
        for (int id : stay_uniq) {
            const size_t k = size_t(layer) * size_t(s.experts) + size_t(id);
            s.heat[k] = s.heat_of(layer, id) + 1.f;
            // When caller will run prepare() for GPU hits/promotions in this same step, prepare() increments
            // layer_uses[layer] and decays the layer once; align heat_at and pre-compensate credit_decode.
            s.heat_at[k] = s.layer_uses[size_t(layer)] + (will_call_gpu ? 1u : 0u);
        }
        if (use_adaptive) {
            s.policy.adapt_w_long(layer, bank.cap, stay_uniq, std::max(1, n_tokens));
            const float w = 1.0f / float(std::max(1, n_tokens));
            if (!will_call_gpu) {
                s.policy.decay_layer(layer, ExpertHeatPolicy::kShortDecay, ExpertHeatPolicy::kLongDecay);
                s.policy.credit_decode(layer, stay_uniq, w);
            } else {
                s.policy.credit_decode_split(layer, stay_uniq,
                                             w / ExpertHeatPolicy::kShortDecay,
                                             w / ExpertHeatPolicy::kLongDecay);
            }
        }
    }
    return promote;
}

void MixedExpertCache::set_deterministic(bool on, uint64_t tier_lag) noexcept {
    state_->det = on;
    state_->det_tier_lag = tier_lag;
}

void MixedExpertCache::det_tick() {
    state_->det = true;
    ++state_->det_epoch;
}

bool MixedExpertCache::can_promote_async(int layer) const {
    const auto & s = *state_;
    if (!s.async_promote_capable()) return false;
    const auto it = s.banks.find(layer);
    if (it == s.banks.end()) return false;
    return s.reap_ready(*it->second);
}

bool MixedExpertCache::quiesce_drip_noexcept() noexcept {
    auto & s = *state_;
    if (!s.drip) return true;
    const cudaError_t e = cudaStreamSynchronize(s.drip);
    if (e == cudaSuccess) {
        s.drip_flying = false;
        s.drip_unmark();
        return true;
    }
    return false;
}

int MixedExpertCache::promote_async(int layer, const std::vector<int> & expert_ids, bool defer_heat) {
    if (expert_ids.empty()) return 0;
    std::vector<AsyncPromoteItem> items;
    items.reserve(expert_ids.size());
    for (int id : expert_ids) items.push_back({layer, id, defer_heat});
    return promote_async_batch(items, /*max_bytes=*/0);
}

int MixedExpertCache::promote_async_batch(const std::vector<AsyncPromoteItem> & items, size_t max_bytes) {
    auto & s = *state_;
    if (items.empty() || !s.async_promote_capable()) return 0;
    if (s.drip_flying) {
        if (!s.copy_landed(s.drip_done, s.drip_epoch)) return 0;  // keep at most 1 async promotion flight across the rank
        s.drip_flying = false;
        s.drip_unmark();
    }
    if (!s.drip) {
        int least = 0, greatest = 0;
        checked(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        checked(cudaStreamCreateWithPriority(&s.drip, cudaStreamNonBlocking, least));
    }
    if (!s.drip_done) checked(cudaEventCreateWithFlags(&s.drip_done, cudaEventDisableTiming));
    s.tier_poll();
    struct UnpinTier { HostExpertTier * t; ~UnpinTier() { if (t) t->unpin_all(); } } unpin_tier{s.tier};

    const bool use_adaptive = s.adaptive_heat && s.policy.layers > 0;
    const bool tier_do_demote = s.tier_copy_back || s.tier_decode_exclusive;
    const bool tier_do_release = s.tier_copy_back || s.tier_decode_exclusive;

    struct Commit {
        int slot, old_id, id;
        uint64_t old_age, old_pf_age;
        uint8_t old_spec, old_transient;
    };
    struct Selected {
        int id = -1;
        bool defer_heat = false;
        const char * packed_src = nullptr;
    };
    struct LayerGroup {
        int layer = -1;
        State::Bank * bank = nullptr;
        size_t exp_b = 0;
        std::vector<Selected> want;
        std::vector<void *> back_dst, h2d_dst;
        std::vector<const void *> back_src, h2d_src;
        std::vector<size_t> back_bytes, h2d_bytes;
        std::vector<State::DownTransJob> back_col_down;
        std::vector<State::DownTransJob> h2d_col_down;
        std::vector<Commit> commits;
        bool h2d_started = false;
    };

    // Phase 1: filter valid candidates up to `max_bytes` (always admitting at least one valid item)
    // and touch every source block in HostTier BEFORE any demote() so no demotion in a shared size class
    // can evict another selected item's source block within this batch.
    std::vector<LayerGroup> groups;
    size_t selected_bytes = 0;
    size_t selected_count = 0;
    for (const auto & item : items) {
        if (item.layer < 0 || item.layer >= s.layers || item.expert_id < 0 || item.expert_id >= s.experts) continue;
        const auto bit = s.banks.find(item.layer);
        if (bit == s.banks.end()) continue;
        State::Bank & bank = *bit->second;
        if (!s.reap_ready(bank)) continue;
        if (std::find(bank.ids.begin(), bank.ids.end(), item.expert_id) != bank.ids.end()) continue;
        if (s.tier->peek(item.layer, item.expert_id) < 0) continue;

        auto git = std::find_if(groups.begin(), groups.end(),
                                [&](const LayerGroup & g) { return g.layer == item.layer; });
        if (git != groups.end()) {
            const bool dup = std::any_of(git->want.begin(), git->want.end(),
                                         [&](const Selected & x) { return x.id == item.expert_id; });
            if (dup) continue;
        }
        const size_t exp_b = State::expert_bytes(bank);
        if (selected_count > 0 && max_bytes > 0) {
            if (selected_bytes >= max_bytes) break;
            if (selected_bytes + exp_b > max_bytes) continue;
        }

        const char * packed_src = s.tier->find_pinned(item.layer, item.expert_id);
        if (!packed_src) continue;
        s.validate_prepacked(bank, packed_src);
        if (git == groups.end()) {
            groups.push_back(LayerGroup{});
            git = groups.end() - 1;
            git->layer = item.layer;
            git->bank = &bank;
            git->exp_b = exp_b;
        }
        git->want.push_back({item.expert_id, item.defer_heat, packed_src});
        selected_bytes += exp_b;
        ++selected_count;
    }
    if (selected_count == 0) return 0;

    std::vector<std::pair<int, int>> demoted;
    demoted.reserve(selected_count);
    int total_commits = 0;
    try {
        // Phase 2: pick victims, allocate demotion homes, and update bank metadata per layer group.
        for (auto & grp : groups) {
            const int layer = grp.layer;
            State::Bank & bank = *grp.bank;
            const size_t n_want = grp.want.size();
            grp.back_dst.reserve(n_want * 6u);
            grp.back_src.reserve(n_want * 6u);
            grp.back_bytes.reserve(n_want * 6u);
            grp.h2d_dst.reserve(n_want * 6u);
            grp.h2d_src.reserve(n_want * 6u);
            grp.h2d_bytes.reserve(n_want * 6u);
            grp.commits.reserve(n_want);

            // Protect every expert requested for this layer (including already-resident IDs filtered in Phase 1).
            auto is_protected = [&](int e) {
                if (e < 0) return false;
                return std::any_of(items.begin(), items.end(), [&](const AsyncPromoteItem & req) {
                    return req.layer == layer && req.expert_id == e;
                });
            };
            for (const auto & sel : grp.want) {
                if (std::find(bank.ids.begin(), bank.ids.end(), sel.id) != bank.ids.end()) continue;
                std::vector<uint8_t> unfit;
                if (bank.sized) {
                    unfit.resize(size_t(bank.cap));
                    for (int j = 0; j < bank.cap; ++j) unfit[size_t(j)] = !bank.fits(j, sel.id);
                }
                int target = bank.sized ? bank.smallest_empty(sel.id, [](int) { return false; }) : -1;
                bool skipped_drip = false;
                for (int pass = 0; pass < 2 && target < 0; ++pass) {
                    for (int j = 0; j < bank.cap; ++j) {
                        const int old = bank.ids[size_t(j)];
                        if (is_protected(old) || bank.dripping[size_t(j)] || (!unfit.empty() && unfit[size_t(j)])) continue;
                        if (pass == 0 && bank.in_use[size_t(j)]) continue;
                        if (old < 0) { target = j; break; }
                        if (bank.scan_transient[size_t(j)] != 0) {
                            if (target < 0 || bank.ages[size_t(j)] < bank.ages[size_t(target)]) target = j;
                        }
                    }
                }
                if (target < 0 && use_adaptive) {
                    static const std::vector<uint8_t> no_protected;
                    target = s.policy.pick_victim(layer, bank.ids, bank.ages, bank.dripping, is_protected,
                                                  no_protected, false, skipped_drip, &bank.in_use, unfit.empty() ? nullptr : &unfit);
                    // Under partial-RAM demotion, prefer evicting a RAM-backed VRAM slot (zero D2H copy and
                    // zero HostTier eviction) over a VRAM-only ("homeless") resident when heat is comparable.
                    const int target_id = (target >= 0) ? bank.ids[size_t(target)] : -1;
                    if (target_id >= 0 && tier_do_demote && s.tier->peek(layer, target_id) < 0) {
                        const float max_ram_sc = s.policy.blended(layer, target_id) * 1.15f + 0.05f;
                        const bool target_in_use = bank.in_use[size_t(target)] != 0;
                        int best_ram = -1;
                        float best_ram_sc = 0.0f;
                        for (int j = 0; j < bank.cap; ++j) {
                            const int old = bank.ids[size_t(j)];
                            if (old < 0 || is_protected(old) || bank.dripping[size_t(j)] ||
                                (!unfit.empty() && unfit[size_t(j)])) continue;
                            if (!target_in_use && bank.in_use[size_t(j)]) continue;
                            if (s.tier->peek(layer, old) < 0) continue;
                            const float vj = s.policy.blended(layer, old);
                            if (vj <= max_ram_sc &&
                                (best_ram < 0 || vj < best_ram_sc ||
                                 (vj == best_ram_sc && bank.ages[size_t(j)] < bank.ages[size_t(best_ram)]))) {
                                best_ram = j;
                                best_ram_sc = vj;
                            }
                        }
                        if (best_ram >= 0) target = best_ram;
                    }
                } else if (target < 0) {
                    double vt = 0.0;
                    for (int pass = 0; pass < 2 && target < 0; ++pass) {
                        for (int j = 0; j < bank.cap; ++j) {
                            const int old = bank.ids[size_t(j)];
                            if (is_protected(old) || bank.dripping[size_t(j)] || (!unfit.empty() && unfit[size_t(j)])) continue;
                            if (pass == 0 && bank.in_use[size_t(j)]) continue;
                            if (old < 0) { target = j; break; }
                            const double vj = s.heat_of(layer, old);
                            if (target < 0 || vj < vt || (vj == vt && bank.ages[size_t(j)] < bank.ages[size_t(target)])) {
                                target = j;
                                vt = vj;
                            }
                        }
                    }
                }
                if (target < 0) continue;
                const int old_id = bank.ids[size_t(target)];
                const uint8_t old_transient = bank.scan_transient[size_t(target)];
                const bool col_down = s.layer_down_col_major(bank);
                const size_t down_po = col_down ? bank_down_plane_offset(bank) : 0u;
                if (tier_do_demote && old_id >= 0 && !old_transient) {
                    const uint16_t hint = s.demote_freq_hint(layer, old_id);
                    if (char * home = s.tier->demote(layer, old_id, s.tier_fence, hint)) {
                        demoted.push_back({layer, old_id});
                        const size_t d2h_b = for_each_bank_plane(bank, target, old_id, [&](char * dev, size_t po, size_t bytes) {
                            grp.back_dst.push_back(home + po);
                            grp.back_src.push_back(dev);
                            grp.back_bytes.push_back(bytes);
                        }, col_down);
                        if (col_down) {
                            grp.back_col_down.push_back(State::make_bank_down_d2h_job(bank, target, home, down_po));
                        }
                        ++s.counters.demote_copies;
                        s.counters.demote_bytes += d2h_b;
                    } else if (s.tier->peek(layer, old_id) >= 0) {
                        ++s.counters.demote_skipped;
                    }
                } else if (s.tier && old_id >= 0 && !bank.temporary) {
                    s.tier->restore_if_held(layer, old_id);
                }
                const size_t off = for_each_bank_plane(bank, target, sel.id, [&](char * dev, size_t po, size_t bytes) {
                    grp.h2d_dst.push_back(dev);
                    grp.h2d_src.push_back(sel.packed_src + po);
                    grp.h2d_bytes.push_back(bytes);
                    ++s.counters.miss_copies;
                }, col_down);
                if (col_down) {
                    grp.h2d_col_down.push_back(State::make_bank_down_h2d_job(bank, target, sel.packed_src, down_po));
                    s.counters.miss_copies += 2;
                }
                s.counters.transfer_bytes += off;
                s.counters.miss_copy_bytes += off;
                if (old_id >= 0) ++s.counters.evictions;
                ++s.counters.misses;

                grp.commits.push_back({target, old_id, sel.id, bank.ages[size_t(target)], bank.pf_age[size_t(target)],
                                       bank.speculative[size_t(target)], old_transient});
                s.note_evict(layer, bank, target);
                s.note_fetch(layer, sel.id, grp.exp_b);
                bank.ids[size_t(target)] = sel.id;
                bank.ages[size_t(target)] = sel.defer_heat ? 0 : ++s.clock;
                bank.pf_age[size_t(target)] = 0;
                bank.speculative[size_t(target)] = 0;
                bank.scan_transient[size_t(target)] = tier_do_release ? 0u : 1u;
                bank.inflight[size_t(target)] = 1;
                ++total_commits;
            }
        }
        if (total_commits == 0) return 0;

        // Phase 3: order background D2H+H2D after compute on `s.stream` and prior copies on `s.miss_stream`,
        // then submit each layer's copies and record per-layer `bank.ready` events before one `drip_done` / epoch.
        if (s.miss_stream) {
            if (!s.order_ev) checked(cudaEventCreateWithFlags(&s.order_ev, cudaEventDisableTiming));
            checked(cudaEventRecord(s.order_ev, s.miss_stream));
            checked(cudaStreamWaitEvent(s.drip, s.order_ev, 0));
        }
        cudaEvent_t last_released = nullptr;
        for (auto & grp : groups) {
            if (grp.commits.empty()) continue;
            State::Bank & bank = *grp.bank;
            if (!bank.released) checked(cudaEventCreateWithFlags(&bank.released, cudaEventDisableTiming));
            checked(cudaEventRecord(bank.released, s.stream));
            bank.used = true;
            last_released = bank.released;
        }
        if (last_released) checked(cudaStreamWaitEvent(s.drip, last_released, 0));
        for (auto & grp : groups) {
            if (grp.commits.empty()) continue;
            State::Bank & bank = *grp.bank;
            if (!grp.back_dst.empty()) {
                checked(tqllm_cuda::memcpy_batch_async(grp.back_dst.data(), grp.back_src.data(), grp.back_bytes.data(),
                                                       grp.back_dst.size(), s.drip, true));
            }
            if (!grp.back_col_down.empty()) s.d2h_col_down_batch(grp.layer, grp.back_col_down, s.drip);
            if (!grp.h2d_dst.empty()) {
                grp.h2d_started = true;
                checked(tqllm_cuda::memcpy_batch_async(grp.h2d_dst.data(), grp.h2d_src.data(), grp.h2d_bytes.data(),
                                                       grp.h2d_dst.size(), s.drip, true));
            }
            if (!grp.h2d_col_down.empty()) {
                grp.h2d_started = true;
                s.h2d_col_down_batch(grp.layer, grp.h2d_col_down, s.drip);
            }
            if (!bank.ready) checked(cudaEventCreateWithFlags(&bank.ready, cudaEventDisableTiming));
            checked(cudaEventRecord(bank.ready, s.drip));
            bank.pending = true;
            bank.ready_epoch = s.det_epoch;
        }
        checked(cudaEventRecord(s.drip_done, s.drip));
        s.drip_flying = true;
        s.drip_epoch = s.det_epoch;
        if (tier_do_release) {
            for (const auto & grp : groups) {
                for (const auto & c : grp.commits) s.tier->release(grp.layer, c.id);
            }
        }
        s.tier_epoch(s.drip, std::max(s.default_tier_lag(), uint64_t(std::max(1, s.layers))));
        return total_commits;
    } catch (...) {
        const bool drip_synced = !s.drip || cudaStreamSynchronize(s.drip) == cudaSuccess;
        for (auto & grp : groups) {
            State::Bank & bank = *grp.bank;
            for (const auto & c : grp.commits) {
                if (bank.ids[size_t(c.slot)] == c.id) {
                    if (grp.h2d_started || !drip_synced) {
                        // H2D submission may have overwritten slot contents (or drip failed to drain):
                        // invalidate instead of restoring old_id.
                        bank.ids[size_t(c.slot)] = -1;
                        bank.ages[size_t(c.slot)] = 0;
                        bank.pf_age[size_t(c.slot)] = 0;
                        bank.speculative[size_t(c.slot)] = 0;
                        bank.scan_transient[size_t(c.slot)] = 0;
                    } else {
                        bank.ids[size_t(c.slot)] = c.old_id;
                        bank.ages[size_t(c.slot)] = c.old_age;
                        bank.pf_age[size_t(c.slot)] = c.old_pf_age;
                        bank.speculative[size_t(c.slot)] = c.old_spec;
                        bank.scan_transient[size_t(c.slot)] = c.old_transient;
                    }
                    bank.inflight[size_t(c.slot)] = 0;
                }
            }
            if (drip_synced) bank.pending = false;
        }
        if (drip_synced) {
            s.drip_flying = false;
            for (const auto & [l, old_id] : demoted) s.tier->discard(l, old_id);
        }
        throw;
    }
}

void MixedExpertCache::begin_cpu_lane_fetch(int layer, const std::vector<int> & expert_ids,
                                            HostExpertTier::CpuLaneFetch & out, bool is_decode) {
    auto & s = *state_;
    if (out.async_active || !out.miss_pos.empty() ||
        (s.tier && (s.tier->cpu_lane_fetch_active() || s.tier->read_into_active())))
        throw std::logic_error("mixed cache: overlapping cpu lane fetch");
    out = HostExpertTier::CpuLaneFetch{};
    if (!s.tier || layer < 0 || layer >= s.layers || expert_ids.empty()) {
        out.layer = layer;
        out.ids = expert_ids;
        out.ptrs.assign(expert_ids.size(), nullptr);
        return;
    }
    s.sync_layer_ready_host(layer);
    s.tier_epoch();
    try {
        s.tier->begin_cpu_lane_fetch(layer, expert_ids, s.tier_fence, out, is_decode);
    } catch (...) {
        if (!s.tier->cpu_lane_fetch_active()) s.tier->unpin_all();
        throw;
    }
}

bool MixedExpertCache::take_ready_cpu_lane_misses(HostExpertTier::CpuLaneFetch & out, std::vector<size_t> & ready_u) {
    auto & s = *state_;
    if (!s.tier) {
        ready_u.clear();
        return false;
    }
    return s.tier->take_ready_cpu_lane_misses(out, ready_u);
}

void MixedExpertCache::finish_cpu_lane_fetch(HostExpertTier::CpuLaneFetch & out) {
    auto & s = *state_;
    if (!s.tier) return;
    s.tier->finish_cpu_lane_fetch(out);
}

void MixedExpertCache::abort_cpu_lane_fetch(HostExpertTier::CpuLaneFetch & out) noexcept {
    auto & s = *state_;
    if (!s.tier) return;
    s.tier->abort_cpu_lane_fetch(out);
    if (!s.tier->cpu_lane_fetch_active()) s.tier->unpin_all();
}

void MixedExpertCache::release_host_tier_pins() {
    auto & s = *state_;
    if (s.tier) s.tier->unpin_all();
}

void MixedExpertCache::pin_host_tier_ram_hits_ext(int layer, const std::vector<int> & expert_ids,
                                                  std::vector<const char *> & out_ptrs, std::vector<int> & out_blocks) {
    auto & s = *state_;
    out_ptrs.assign(expert_ids.size(), nullptr);
    out_blocks.clear();
    if (!s.tier || layer < 0 || layer >= s.layers || expert_ids.empty()) return;
    s.sync_layer_ready_host(layer);
    s.tier_poll();
    s.tier->pin_ram_hits_ext(layer, expert_ids, out_ptrs, out_blocks);
}

void MixedExpertCache::unpin_host_tier_ext(int layer, const std::vector<int> & blocks) {
    auto & s = *state_;
    if (s.tier && layer >= 0 && layer < s.layers && !blocks.empty()) s.tier->unpin_ext_blocks(layer, blocks);
}

void MixedExpertCache::begin_host_tier_read_into(int layer, const std::vector<int> & expert_ids,
                                                 char * stage_buf, size_t stage_stride, bool admit_free,
                                                 HostExpertTier::ReadIntoJob & out,
                                                 int * cold_evict_budget,
                                                 const std::vector<uint8_t> * admit_mask) {
    auto & s = *state_;
    if (out.active || out.async_active ||
        (s.tier && (s.tier->read_into_active() || s.tier->cpu_lane_fetch_active())))
        throw std::logic_error("mixed cache: overlapping host tier read_into");
    if (!s.tier || layer < 0 || layer >= s.layers || expert_ids.empty()) {
        out = HostExpertTier::ReadIntoJob{};
        out.layer = layer;
        out.ids = expert_ids;
        out.ptrs.assign(expert_ids.size(), nullptr);
        return;
    }
    s.sync_layer_ready_host(layer);
    s.tier_poll();
    s.tier->begin_read_into(layer, expert_ids, stage_buf, stage_stride, admit_free, out,
                            cold_evict_budget, admit_mask);
}

void MixedExpertCache::finish_host_tier_read_into(HostExpertTier::ReadIntoJob & out) {
    auto & s = *state_;
    if (s.tier) s.tier->finish_read_into(out);
}

void MixedExpertCache::abort_host_tier_read_into(HostExpertTier::ReadIntoJob & out) noexcept {
    auto & s = *state_;
    if (s.tier) s.tier->abort_read_into(out);
}

void MixedExpertCache::sync_host_tier_epochs() {
    auto & s = *state_;
    if (!s.tier) return;
    while (!s.tier_evs.empty()) {
        checked(cudaEventSynchronize(s.tier_evs.front().ev));
        s.tier->complete(s.tier_evs.front().mark + 1);
        s.tier_spare_evs.push_back(s.tier_evs.front().ev);
        s.tier_evs.pop_front();
    }
}

size_t MixedExpertCache::init_transient_scratch(int num_slots, size_t max_slot_bytes) {
    auto & s = *state_;
    const bool drop = (num_slots < 2 || (num_slots & 1) != 0 || max_slot_bytes == 0);
    s.reset_transient_scratch(/*free_owned=*/drop, /*throwing=*/true);
    if (drop) return 0;
    const size_t need = max_slot_bytes * size_t(num_slots) + 6u * (size_t(65536) + 256u);
    if (need > s.scratch_bytes) {
        if (s.scratch_dev) { cudaFree(s.scratch_dev); s.scratch_dev = nullptr; s.scratch_bytes = 0; }
        void * p = nullptr;
        checked(cudaMalloc(&p, need));
        s.scratch_dev = static_cast<char *>(p);
        s.scratch_bytes = need;
    }
    s.scratch_slots = num_slots;
    return s.scratch_bytes;
}

void MixedExpertCache::attach_external_transient_scratch(void * dev_ptr, size_t bytes, int num_slots) {
    auto & s = *state_;
    s.reset_transient_scratch(/*free_owned=*/true, /*throwing=*/true);
    if (!dev_ptr || bytes == 0 || num_slots < 2 || (num_slots & 1) != 0) return;
    s.scratch_dev = static_cast<char *>(dev_ptr);
    s.scratch_bytes = bytes;
    s.scratch_slots = num_slots;
    s.scratch_external = true;
}

void MixedExpertCache::detach_external_transient_scratch() noexcept {
    auto & s = *state_;
    if (!s.scratch_external) return;
    s.reset_transient_scratch(/*free_owned=*/false, /*throwing=*/false);
}

int MixedExpertCache::transient_scratch_slots() const { return state_->scratch_slots; }

MixedExpertCache::TransientScratchBatch MixedExpertCache::stage_transient_scratch(
    int layer, const std::vector<int> & expert_ids, const std::vector<const char *> & ptrs, int group,
    const uint8_t * ptr_row_major) {
    auto & s = *state_;
    if (group < 0 || group > 1) throw std::invalid_argument("mixed cache: invalid transient scratch group");
    if (!s.scratch_dev || s.scratch_slots < 2)
        throw std::logic_error("mixed cache: transient scratch not initialized");
    const int half = s.scratch_slots / 2;
    const int count = int(ptrs.size());
    if (count <= 0 || count > half || expert_ids.size() != ptrs.size())
        throw std::invalid_argument("mixed cache: invalid transient scratch batch size");
    for (int i = 0; i < count; ++i) {
        if (!ptrs[size_t(i)]) throw std::invalid_argument("mixed cache: null host pointer in stage_transient_scratch");
    }
    std::array<size_t, 3> stride{}, aux_stride{};
    std::array<Mat, 3> base_mats{};
    int base_cap = 0;
    bool col_down = false;
    bool sized_bank = false;
    if (const auto it = s.banks.find(layer); it != s.banks.end()) {
        const auto & bank = *it->second;
        stride = bank.stride;
        aux_stride = bank.aux_stride;
        base_mats = bank.matrices;
        base_cap = bank.cap;
        col_down = s.layer_down_col_major(bank);
        sized_bank = bank.sized != nullptr;
    } else if (const auto cit = s.saved_cap.find(layer); cit != s.saved_cap.end() && cit->second > 0) {
        const auto & sm = s.saved_mat.at(layer);
        const auto & sp = s.saved_piece.at(layer);
        const auto & st = s.saved_type.at(layer);
        for (int p = 0; p < 3; ++p) {
            stride[size_t(p)] = sp[size_t(2 * p)];
            aux_stride[size_t(p)] = sp[size_t(2 * p + 1)];
            base_mats[size_t(p)] = sm[size_t(p)];
        }
        base_cap = cit->second;
        col_down = s.layer_down_col_major_layout(layer, stride[2], aux_stride[2], st[2]);
    } else {
        throw std::logic_error("mixed cache: transient scratch requires built or probed layer layout");
    }

    size_t total_need = 0;
    for (int p = 0; p < 3; ++p) {
        if (!stride[size_t(p)]) continue;
        total_need += expert_bank_piece_span(stride[size_t(p)] * size_t(s.scratch_slots));
        if (aux_stride[size_t(p)]) total_need += expert_bank_piece_span(aux_stride[size_t(p)] * size_t(s.scratch_slots));
    }
    if (total_need > s.scratch_bytes)
        throw std::runtime_error("mixed cache: transient scratch too small for layer layout");

    char * base = s.scratch_dev;
    std::array<Mat, 3> mats{};
    for (int p = 0; p < 3; ++p) {
        if (!stride[size_t(p)]) { mats[size_t(p)] = {}; continue; }
        Mat m = base_mats[size_t(p)];
        m.rows = (m.rows / base_cap) * s.scratch_slots;
        if (sized_bank || s.sized(layer)) { m.meta = nullptr; m.slot_offsets = nullptr; }  // scratch slots all have the widest size
        m.p = base;
        base += expert_bank_piece_span(stride[size_t(p)] * size_t(s.scratch_slots));
        if (aux_stride[size_t(p)]) {
            m.aux = base;
            base += expert_bank_piece_span(aux_stride[size_t(p)] * size_t(s.scratch_slots));
        } else {
            m.aux = nullptr;
        }
        if (const auto * of = s.layouts_of(layer, p)) {
            auto & held = s.scratch_layouts[size_t(p)];
            held.resize(size_t(s.scratch_slots));
            for (int i = 0; i < count; ++i) {
                const int id = expert_ids[size_t(i)];
                held[size_t(group * half + i)] = id >= 0 ? of->at(size_t(id)) : 0;
            }
            m.slot_layouts = held.data();
        }
        mats[size_t(p)] = m;
    }

    const bool split = s.miss_stream != nullptr;
    cudaStream_t up = split ? s.miss_stream : s.stream;
    const bool same_layout = s.scratch_has_layout &&
                             s.scratch_last_stride == stride &&
                             s.scratch_last_aux == aux_stride;
    if (split) {
        if (!same_layout) {
            for (int g = 0; g < 2; ++g) {
                if (s.scratch_done_valid[g] && s.scratch_done[g])
                    checked(cudaStreamWaitEvent(up, s.scratch_done[g], 0));
            }
        } else if (s.scratch_done_valid[group] && s.scratch_done[group]) {
            checked(cudaStreamWaitEvent(up, s.scratch_done[group], 0));
        }
    }
    s.scratch_last_stride = stride;
    s.scratch_last_aux = aux_stride;
    s.scratch_has_layout = true;

    const int slot_base = group * half;
    std::vector<void *> dsts;
    std::vector<const void *> srcs;
    std::vector<size_t> bytes;
    std::vector<State::DownTransJob> down_jobs;
    dsts.reserve(size_t(count) * 6u);
    srcs.reserve(size_t(count) * 6u);
    bytes.reserve(size_t(count) * 6u);
    if (col_down) down_jobs.reserve(size_t(count));
    size_t total_b = 0;
    for (int i = 0; i < count; ++i) {
        const char * src = ptrs[size_t(i)];
        if (s.tier && s.tier->has_layer(layer) && expert_ids[size_t(i)] >= 0)
            s.tier->touch_for_dma(layer, expert_ids[size_t(i)]);
        const bool col_down_i = col_down && !(ptr_row_major && ptr_row_major[i]);
        const int slot = slot_base + i;
        size_t po = 0;
        for (int p = 0; p < 3; ++p) {
            if (!stride[size_t(p)]) continue;
            char * dp = static_cast<char *>(const_cast<void *>(mats[size_t(p)].p)) + size_t(slot) * stride[size_t(p)];
            if (p == 2 && col_down_i) {
                char * da = static_cast<char *>(const_cast<void *>(mats[size_t(p)].aux)) + size_t(slot) * aux_stride[size_t(p)];
                down_jobs.push_back({src + po, src + po + stride[size_t(p)], dp, da, stride[size_t(p)], aux_stride[size_t(p)]});
                po += stride[size_t(p)] + aux_stride[size_t(p)];
                continue;
            }
            dsts.push_back(dp);
            srcs.push_back(src + po);
            bytes.push_back(stride[size_t(p)]);
            po += stride[size_t(p)];
            if (aux_stride[size_t(p)]) {
                char * da = static_cast<char *>(const_cast<void *>(mats[size_t(p)].aux)) + size_t(slot) * aux_stride[size_t(p)];
                dsts.push_back(da);
                srcs.push_back(src + po);
                bytes.push_back(aux_stride[size_t(p)]);
                po += aux_stride[size_t(p)];
            }
        }
        total_b += po;
    }
    if (!dsts.empty()) {
        checked(tqllm_cuda::memcpy_batch_async(dsts.data(), srcs.data(), bytes.data(), dsts.size(), up, split));
    }
    if (!down_jobs.empty()) s.h2d_col_down_batch(layer, down_jobs, up);
    s.counters.transfer_bytes += total_b;
    s.counters.miss_copy_bytes += total_b;
    s.counters.miss_copies += dsts.size() + down_jobs.size() * 2u;
    if (split) {
        if (!s.scratch_ready[group]) checked(cudaEventCreateWithFlags(&s.scratch_ready[group], cudaEventDisableTiming));
        checked(cudaEventRecord(s.scratch_ready[group], up));
    }
    if (s.tier) s.tier_epoch();
    return {mats[0], mats[1], mats[2], slot_base, count, group};
}

void MixedExpertCache::wait_transient_scratch(int group) {
    auto & s = *state_;
    if (group < 0 || group > 1) throw std::invalid_argument("mixed cache: invalid transient scratch group");
    if (s.miss_stream && s.scratch_ready[group])
        checked(cudaStreamWaitEvent(s.stream, s.scratch_ready[group], 0));
}

void MixedExpertCache::release_transient_scratch(int group) {
    auto & s = *state_;
    if (group < 0 || group > 1) throw std::invalid_argument("mixed cache: invalid transient scratch group");
    if (s.miss_stream) {
        if (!s.scratch_done[group]) checked(cudaEventCreateWithFlags(&s.scratch_done[group], cudaEventDisableTiming));
        checked(cudaEventRecord(s.scratch_done[group], s.stream));
        s.scratch_done_valid[group] = true;
    }
}

void MixedExpertCache::reset_usage() { auto & s = *state_; std::fill(s.frequency.begin(), s.frequency.end(), 0); std::fill(s.heat.begin(), s.heat.end(), 0.f); if (s.policy.layers) s.policy.reset(); }
void MixedExpertCache::add_device_counters(uint64_t hits, uint64_t misses, uint64_t prefetched, uint64_t bytes) {
    auto & s = *state_; s.counters.hits += hits; s.counters.misses += misses; s.counters.transfer_bytes += bytes; s.prefetch_count += prefetched;
}
// Per-layer slots fitted for this model (see expert_bank_plan.hpp): the environment wins over the file beside the packed
// experts; counts fitted for another slot count are scaled to keep the same total.
void apply_layer_slots(MixedExpertCache & cache, const std::string & experts_path, int slots, const char * env) {
    const char * v = env ? std::getenv(env) : nullptr;
    const bool from_env = v && *v;
    const std::string line = layer_slots_text(env, experts_path);
    if (line.empty()) return;
    const auto caps = parse_layer_slots(line, slots, cache.experts());
    if (caps.empty()) return;
    cache.set_layer_slots(caps);
    std::printf("DECODE per-layer expert slots %d..%d from %s\n", *std::min_element(caps.begin(), caps.end()), cache.slots(),
                (from_env ? env : experts_path + ".slots").c_str());
}
uint64_t MixedExpertCache::clock() const { return state_->clock; }
void MixedExpertCache::set_clock(uint64_t c) { state_->clock = c; }
void MixedExpertCache::clear() {
    auto & s = *state_;
    if (s.tier && (s.tier->cpu_lane_fetch_active() || s.tier->read_into_active()))
        throw std::logic_error("mixed cache: cannot clear during active async fetch");
    s.wait_misses_impl();
    checked(cudaStreamSynchronize(s.stream));
    if (s.miss_stream) checked(cudaStreamSynchronize(s.miss_stream));
    s.drip_quiesce();
    checked(s.raw_repack.sync_split());
    if (s.down_trans_used && s.down_trans_ev) checked(cudaEventSynchronize(s.down_trans_ev));
    if (s.tier) s.tier->complete(s.tier->mark() + 1);
    s.tier_clear_evs();
    s.active = -1; s.banks.clear(); s.refill_queue.clear();
    s.prefill_admit_mask.clear(); s.prefill_admit_rem.clear();
    s.scratch_done_valid[0] = s.scratch_done_valid[1] = false;
    s.scratch_has_layout = false;
    s.down_trans_used = false;
    std::fill(s.frequency.begin(), s.frequency.end(), 0); std::fill(s.heat.begin(), s.heat.end(), 0.f); if (s.policy.layers) s.policy.reset(); s.counters = {}; s.peak = s.clock = 0;
}
}
