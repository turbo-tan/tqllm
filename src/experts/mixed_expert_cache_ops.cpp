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
            const int old = bank->ids[j]; if (keep.count(old) || bank->dripping[size_t(j)]) continue;
            if (target < 0 || old < 0) { target = j; if (old < 0) break; continue; }
            const double vj = slot_value(*bank, j, s.frequency[size_t(layer) * s.experts + old], s.clock);
            const double vt = slot_value(*bank, target, s.frequency[size_t(layer) * s.experts + bank->ids[target]], s.clock);
            if (vj < vt || (vj == vt && s.clock - bank->ages[j] < s.clock - bank->ages[target])) target = j;
        }
        if (target < 0) break;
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
        const size_t off = for_each_bank_plane(*bank, target, [&](char * dev, size_t po, size_t bytes) {
            items.push_back({stage + po, dev, bytes});
        });
        ++staged;
        s.counters.transfer_bytes += off; ++s.prefetch_count;
        bank->ids[target] = id; bank->ages[target] = ++s.clock; bank->speculative[target] = 1; bank->inflight[target] = 1; bank->pf_age[target] = s.clock;
        ++s.frequency[size_t(layer) * s.experts + id];
        keep.insert(id);
    }
    flush();
    if (!bank->ready) checked(cudaEventCreateWithFlags(&bank->ready, cudaEventDisableTiming));
    checked(cudaEventRecord(bank->ready, copy)); bank->pending = true;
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
int MixedExpertCache::drip_refill(size_t budget) {
    auto & s = *state_;
    if (s.refill_queue.empty()) return 0;
    if ((!s.prepacked || s.tier) && s.loader_drip) return drip_from_loader(budget);
    if (!s.prepacked || !s.registered || s.tier) { s.refill_queue.clear(); return 0; }  // pageable pack or tiered source: misses only
    if (s.drip_flying) {
        const cudaError_t q = cudaEventQuery(s.drip_done);
        if (q == cudaErrorNotReady) return 0;
        checked(q); s.drip_flying = false;
    }
    s.drip_unmark();
    if (!s.drip) {
        int least = 0, greatest = 0; checked(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        checked(cudaStreamCreateWithPriority(&s.drip, cudaStreamNonBlocking, least));
        checked(cudaEventCreateWithFlags(&s.drip_done, cudaEventDisableTiming));
    }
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
        ~DripFinish() { if (issued && !recorded) { (void) cudaEventRecord(s.drip_done, s.drip); s.drip_flying = true; } }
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
                while (next_slot < bank->cap) {
                    if (bank->ids[size_t(next_slot)] < 0) { slot = next_slot++; break; }
                    ++next_slot;
                }
                if (slot < 0) { exhausted = true; break; }
                const char * src = nullptr;
                while (qi < q.size() &&
                       (std::find(bank->ids.begin(), bank->ids.end(), q[qi]) != bank->ids.end() ||
                        std::any_of(planned.begin(), planned.end(), [&](const Planned & p) { return p.id == q[qi]; })))
                    ++qi;
                src = qi < q.size() ? s.prepacked(layer, q[qi]) : nullptr;
                if (!src) { exhausted = true; break; }  // no empty slot or nothing left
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
            const size_t off = for_each_bank_plane(*bank, slot, [&](char * dev, size_t po, size_t bytes) {
                batch_dst.push_back(dev); batch_src.push_back(src + po); batch_bytes.push_back(bytes);
            });
            // age 0: a queued expert the answer does not route to is the first victim, never one it uses
            bank->ids[size_t(slot)] = id; bank->ages[size_t(slot)] = 0;
            if (s.drip_slots) { bank->dripping[size_t(slot)] = 1; s.drip_marked.push_back({layer, slot}); }
            else bank->inflight[size_t(slot)] = 1;
            s.counters.transfer_bytes += off; s.counters.pf_copy_bytes += off; ++s.prefetch_count;
            used += off; ++issued; ++here;
        }
        if (!batch_dst.empty())
            checked(tqllm_cuda::memcpy_batch_async(batch_dst.data(), batch_src.data(), batch_bytes.data(), batch_dst.size(), s.drip, true));
        if (here && !s.drip_slots) {
            if (!bank->ready) checked(cudaEventCreateWithFlags(&bank->ready, cudaEventDisableTiming));
            checked(cudaEventRecord(bank->ready, s.drip)); bank->pending = true;
        }
        if (!bank || q.empty()) it = s.refill_queue.erase(it); else ++it;
    }
    if (tqllm::debug_on("drip")) {
        size_t left = 0; for (const auto & [l, q] : s.refill_queue) left += q.size();
        std::fprintf(stderr, "DRIP %d experts %.1f MB, %zu layers / %zu experts still queued\n", issued, used / 1048576.0, s.refill_queue.size(), left);
    }
    if (issued) { checked(cudaEventRecord(s.drip_done, s.drip)); s.drip_flying = true; recorded = true; }
    return issued;
}
// GGUF loader source (DS41, set_loader_drip): no pinned pack to copy from, so the queued experts take the miss path (CPU
// repack, copies on the miss stream) into empty slots only, at least one per call. They are guesses, not uses: prepare's
// use stamp and miss accounting are undone (age 0, frequency and heat as before, the bank's LRU stamp, counted as
// prefetches), so a routed expert is never evicted for one. Like the pack's drip, the bank stays pending on its copies
// until its next prepare, so full_bank() never exposes slots still being written.
int MixedExpertCache::drip_from_loader(size_t budget) {
    auto & s = *state_;
    size_t used = 0; int issued = 0;
    for (auto it = s.refill_queue.begin(); it != s.refill_queue.end() && (used < budget || !issued);) {
        const int layer = it->first; auto & q = it->second;
        const auto b = s.banks.find(layer);
        if (b == s.banks.end()) { it = s.refill_queue.erase(it); continue; }
        State::Bank & bank = *b->second;
        const size_t per = State::expert_bytes(bank);
        const int empty = int(std::count(bank.ids.begin(), bank.ids.end(), -1));
        std::vector<int> batch;
        while (!q.empty() && int(batch.size()) < empty && ((!issued && batch.empty()) || used + per * (batch.size() + 1) <= budget)) {
            const int id = q.front(); q.pop_front();
            if (std::find(bank.ids.begin(), bank.ids.end(), id) == bank.ids.end() &&
                std::find(batch.begin(), batch.end(), id) == batch.end()) batch.push_back(id);
        }
        if (!batch.empty()) {
            const uint64_t bytes_before = s.counters.transfer_bytes;
            const auto slot = prepare_impl(layer, batch, 0, false, false, /*demand_accounting=*/false);
            for (size_t i = 0; i < batch.size(); ++i) {
                bank.ages[size_t(slot[i])] = 0;
                bank.inflight[size_t(slot[i])] = 1;
            }
            s.counters.pf_copy_bytes += s.counters.transfer_bytes - bytes_before;
            s.prefetch_count += batch.size();
            cudaStream_t copies = s.miss_stream ? s.miss_stream : s.stream;
            if (!bank.ready) checked(cudaEventCreateWithFlags(&bank.ready, cudaEventDisableTiming));
            checked(cudaEventRecord(bank.ready, copies)); bank.pending = true;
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
        if (s.own_miss) checked(cudaStreamSynchronize(s.own_miss));
        checked(s.raw_repack.sync_split());
        s.miss_stream = nullptr; s.bound = nullptr; return nullptr;
    }
    s.bound = m;
    if (!s.own_miss) {
        int least = 0, greatest = 0; checked(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        checked(cudaStreamCreateWithPriority(&s.own_miss, cudaStreamNonBlocking, greatest));
    }
    return s.miss_stream = s.own_miss;
}
void MixedExpertCache::release_miss_stream(cudaStream_t mine) { if (mine && state_->bound == mine) set_miss_stream(nullptr); }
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
        rows.push_back({id, (s.adaptive_heat && !host_coherent()) ? s.policy.blended(layer, id) : s.heat_of(layer, id),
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
std::vector<float> MixedExpertCache::begin_prefill_window(int layer, const std::vector<int> & tc, const std::vector<int> & tot, int cap, bool borrowed) {
    return (state_->adaptive_heat && !host_coherent()) ? state_->policy.begin_prefill_window(layer, tc, tot, cap, borrowed) : std::vector<float>{};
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
void MixedExpertCache::set_host_tier(HostExpertTier * tier, bool prefetch, bool copy_back) {
    auto & s = *state_; s.drip_quiesce(); s.tier_ev_pending = false;
    if (tier) { s.prepacked = [tier](int layer, int id) -> const char * { return tier->find(layer, id); }; s.registered = true; }
    else { s.prepacked = nullptr; s.registered = false; }
    s.tier = tier; s.tier_prefetch = prefetch; s.tier_copy_back = copy_back;
}
HostExpertTier * MixedExpertCache::host_tier() const { return state_->tier; }
void MixedExpertCache::tier_before(cudaStream_t other) {
    auto & s = *state_; if (!s.tier) return;
    if (!s.order_ev) checked(cudaEventCreateWithFlags(&s.order_ev, cudaEventDisableTiming));
    checked(cudaEventRecord(s.order_ev, s.miss_stream ? s.miss_stream : s.stream)); checked(cudaStreamWaitEvent(other, s.order_ev, 0));
}
void MixedExpertCache::tier_after(cudaEvent_t done) {
    auto & s = *state_; if (!s.tier) return;
    checked(cudaStreamWaitEvent(s.miss_stream ? s.miss_stream : s.stream, done, 0));
}
Mat MixedExpertCache::gate() const { if (state_->active < 0) throw std::logic_error("mixed cache: no active bank"); return state_->banks.at(state_->active)->matrices[0]; }
Mat MixedExpertCache::up() const { if (state_->active < 0) throw std::logic_error("mixed cache: no active bank"); return state_->banks.at(state_->active)->matrices[1]; }
Mat MixedExpertCache::down() const { if (state_->active < 0) throw std::logic_error("mixed cache: no active bank"); return state_->banks.at(state_->active)->matrices[2]; }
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
void MixedExpertCache::set_layer_slots(const std::vector<int> & caps) {
    auto & s = *state_;
    if (!s.banks.empty()) throw std::logic_error("mixed cache: per-layer slots must be set before the first bank");
    if (int(caps.size()) != s.layers) throw std::invalid_argument("mixed cache: per-layer slots need one count per layer");
    for (int c : caps) if (c <= 0 || c > s.experts) throw std::invalid_argument("mixed cache: per-layer slot count out of range");
    s.layer_cap = caps;
}
void MixedExpertCache::set_layer_tiers(const std::vector<int> & floor, size_t keep_bytes) {
    auto & s = *state_; s.tier_keep = keep_bytes;
    if (int(floor.size()) != s.layers) throw std::invalid_argument("mixed cache: slot tiers need one floor per layer");
    if (s.layer_cap.empty()) s.layer_cap.assign(size_t(s.layers), s.capacity);
    s.layer_target = s.layer_cap; s.layer_floor = floor; s.layer_plan = s.layer_target;
    for (int l = 0; l < s.layers; ++l) s.layer_floor[size_t(l)] = std::clamp(floor[size_t(l)], 1, s.layer_target[size_t(l)]);
}
int MixedExpertCache::plan_slots(int layer) {
    auto & s = *state_;
    if (const auto it = s.banks.find(layer); it != s.banks.end()) return it->second->cap;
    s.choose_cap(layer);
    if (s.planned.empty()) s.planned.resize(size_t(s.layers));
    s.planned[size_t(layer)] = 1;
    return s.cap_of(layer);
}
int MixedExpertCache::temporary_bank_slots(int layer, int max_slots) const {
    const auto & s = *state_;
    const int target = s.layer_target.empty() ? s.cap_of(layer) : s.layer_target[size_t(layer)];
    return std::clamp(max_slots, 1, target);
}
bool MixedExpertCache::needs_regrow() const {
    const auto & s = *state_;
    if (s.layer_target.empty()) return false;
    if (!s.layer_plan.empty() && s.layer_target != s.layer_plan) return true;
    for (const auto & [l, b] : s.banks) {
        const int target = !s.layer_plan.empty() ? s.layer_plan[size_t(l)] : s.layer_target[size_t(l)];
        if (b->cap < target) return true;
    }
    return false;
}
int MixedExpertCache::regrow(size_t keep_free) {
    auto & s = *state_; s.drip_quiesce(); if (s.layer_target.empty()) return 0;
    // the targets go back to the plan: a shrink_to_free for an earlier request's state (a kept K/V grown for a longer
    // prompt) lowered them, and every later short request then ran on the smaller banks with the memory left free
    // (RTX 3090, 32K then 128K: 12.0 of 15.8 GB of banks and ~3.7 GB free for every short row after it)
    if (!s.layer_plan.empty()) s.layer_target = s.layer_plan;
    int n = 0;
    // a bank below its target is rebuilt at the target now, with the experts it held: releasing it for a later prepare
    // let the bank refill take the freed memory first, and decode then built those layers' banks by evicting others
    for (int l = 0; l < s.layers; ++l) {
        const auto it = s.banks.find(l);
        if (it == s.banks.end() || it->second->cap >= s.layer_target[size_t(l)]) continue;
        size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
        const size_t grow = size_t(s.layer_target[size_t(l)] - it->second->cap) * s.slot_bytes(l);
        if (fr < keep_free + grow) continue;
        std::vector<int> held; for (int id : it->second->ids) if (id >= 0) held.push_back(id);
        const int was = s.layer_cap[size_t(l)]; ++n;
        s.layer_cap[size_t(l)] = s.layer_target[size_t(l)];
        if (s.rebuild_in_place(l, held, std::min(keep_free, size_t(64) << 20))) continue;
        s.layer_cap[size_t(l)] = was; release_bank(l); s.layer_cap[size_t(l)] = s.layer_target[size_t(l)];
        if (s.planned.size() != size_t(s.layers)) s.planned.assign(size_t(s.layers), 0);
        s.planned[size_t(l)] = 1;  // built at the target, not sized again by choose_cap
        if (!held.empty()) { (void) prepare(l, held); wait_misses(); }
    }
    return n;
}
int MixedExpertCache::shrink_to_free(size_t need, int floor_slots, bool preserve_full) {
    auto & s = *state_; s.drip_quiesce();
    if (s.layer_cap.empty()) s.layer_cap.assign(size_t(s.layers), s.capacity);
    std::vector<int> caps(size_t(s.layers)), floor(size_t(s.layers), std::max(1, floor_slots)); std::vector<size_t> sb(size_t(s.layers));
    for (int l = 0; l < s.layers; ++l) {
        const auto it = s.banks.find(l);
        caps[size_t(l)] = it != s.banks.end() ? it->second->cap : s.cap_of(l); sb[size_t(l)] = it != s.banks.end() ? s.slot_bytes(l) : 0;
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
        if (int(held.size()) > next[size_t(l)]) held.resize(size_t(next[size_t(l)]));
        const int was = s.layer_cap[size_t(l)]; ++n;
        s.layer_cap[size_t(l)] = next[size_t(l)];
        if (!s.layer_target.empty()) s.layer_target[size_t(l)] = std::min(s.layer_target[size_t(l)], next[size_t(l)]);
        if (s.rebuild_in_place(l, held, size_t(64) << 20)) continue;
        s.layer_cap[size_t(l)] = was; release_bank(l); s.layer_cap[size_t(l)] = next[size_t(l)];
        if (s.planned.size() != size_t(s.layers)) s.planned.assign(size_t(s.layers), 0);
        s.planned[size_t(l)] = 1;  // built at this size, not sized again by choose_cap
        if (!held.empty()) { (void) prepare(l, held); wait_misses(); }
    }
    return n;
}
int MixedExpertCache::grow_into(size_t keep_free, int max_slots) {
    auto & s = *state_; s.drip_quiesce();
    if (s.layer_cap.empty()) s.layer_cap.assign(size_t(s.layers), s.capacity);  // uniform slots: the per-layer caps start equal
    size_t per = 0; for (const auto & [l, b] : s.banks) per += s.slot_bytes(l);  // one more slot in every banked layer
    size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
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
            const std::vector<int> extra(want.begin() + std::ptrdiff_t(held.size()), want.end());
            if (!extra.empty()) { (void) prepare(l, extra); wait_misses(); }
            continue;
        }
        s.layer_cap[size_t(l)] = was; release_bank(l); s.layer_cap[size_t(l)] = cap;
        if (s.planned.size() != size_t(s.layers)) s.planned.assign(size_t(s.layers), 0);
        s.planned[size_t(l)] = 1;  // built at this size, not sized again by choose_cap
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
                  present ? State::expert_bytes(*it->second) : 0, !host_coherent(), s.clock};
    for (int id = 0; id < s.experts; ++id) {
        const size_t k = size_t(layer) * s.experts + id;
        const uint32_t elapsed = s.layer_uses[layer] - s.heat_at[k];
        st.history[id] = {elapsed >= 256 ? 0.f : s.heat[k], uint8_t(std::min(elapsed, 255u)), s.frequency[k]};
    }
    return st;
}
void MixedExpertCache::bank_import(int layer, const BankState & st) {
    auto & s = *state_; s.drip_quiesce(); auto & b = *s.banks.at(layer);
    if (int(st.ids.size()) != b.cap || int(st.ages.size()) != b.cap || int(st.freq.size()) != s.experts)
        throw std::invalid_argument("mixed cache: imported bank state has the wrong shape");
    b.ids = st.ids; b.ages = st.ages; std::fill(b.speculative.begin(), b.speculative.end(), 0); std::fill(b.inflight.begin(), b.inflight.end(), 0); std::fill(b.pf_age.begin(), b.pf_age.end(), 0);
    std::copy(st.freq.begin(), st.freq.end(), s.frequency.begin() + size_t(layer) * s.experts);
}
Mat MixedExpertCache::bank_mat(int layer, int projection) const {
    const auto & s = *state_; const auto it = s.banks.find(layer);
    return it != s.banks.end() ? it->second->matrices.at(projection) : s.saved_mat.at(layer).at(size_t(projection));
}
bool MixedExpertCache::has_layout(int layer) const { return state_->saved_mat.count(layer) != 0; }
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
        checked(cudaMallocHost(reinterpret_cast<void **>(&s.staging), need)); s.staging_bytes = need;
    }
    if (grow_alt) {
        if (s.staging_alt) cudaFreeHost(s.staging_alt);
        s.staging_alt = nullptr; s.staging_alt_bytes = 0;
        checked(cudaMallocHost(reinterpret_cast<void **>(&s.staging_alt), need)); s.staging_alt_bytes = need;
    }
    if (grow_dev) {
        if (s.device_staging) { cudaFree(s.device_staging); s.device_staging = nullptr; s.device_staging_bytes = 0; }
        checked(cudaMalloc(reinterpret_cast<void **>(&s.device_staging), need)); s.device_staging_bytes = need;
    }
}
std::vector<int> MixedExpertCache::evict_until_free(size_t want, int protect) {
    auto & s = *state_; std::vector<int> out;
    s.wait_misses_impl(); checked(cudaDeviceSynchronize());  // no kernel or copy may still use a victim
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
    if (s.tier_copies_back()) s.demote_bank(layer, *it->second);
    else checked(cudaDeviceSynchronize());  // no kernel or copy may still use the bank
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
    const bool use_adaptive = s.adaptive_heat && !host_coherent();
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
        std::vector<int> committed_misses;
        if (!vm.empty()) {
            committed_misses.reserve(vm.size());
            for (int id : vm)
                if (id >= 0 && id < s.experts && s.mark[size_t(id)] == s.gen) committed_misses.push_back(id);
            s.policy.adapt_w_long(layer, bank.cap, committed_misses, n_committed);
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
    auto & s = *state_; s.wait_misses_impl(); checked(cudaStreamSynchronize(s.stream)); s.drip_quiesce();
    checked(s.raw_repack.sync_split());
    s.active = -1; s.banks.clear(); s.refill_queue.clear();
    std::fill(s.frequency.begin(), s.frequency.end(), 0); std::fill(s.heat.begin(), s.heat.end(), 0.f); if (s.policy.layers) s.policy.reset(); s.counters = {}; s.peak = s.clock = 0;
}
}
