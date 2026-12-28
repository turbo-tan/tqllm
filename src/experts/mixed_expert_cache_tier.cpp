#include "mixed_expert_cache_state.hpp"

namespace tqllm {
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
void * MixedExpertCache::transient_scratch_data() const noexcept { return state_->scratch_dev; }
size_t MixedExpertCache::transient_scratch_bytes() const noexcept { return state_->scratch_bytes; }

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
    const auto own = s.sized(layer);
    const bool compact = s.compact_host_block(layer);
    size_t total_b = 0;
    for (int i = 0; i < count; ++i) {
        const char * src = ptrs[size_t(i)];
        const int id = expert_ids[size_t(i)];
        if (s.tier && s.tier->has_layer(layer) && id >= 0) s.tier->touch_for_dma(layer, id);
        const bool col_down_i = col_down && !(ptr_row_major && ptr_row_major[i]);
        const int slot = slot_base + i;
        size_t po = 0;
        for (int p = 0; p < 3; ++p) {
            if (!stride[size_t(p)]) continue;
            char * dp = static_cast<char *>(const_cast<void *>(mats[size_t(p)].p)) + size_t(slot) * stride[size_t(p)];
            const size_t bp = (own && id >= 0) ? size_t(own->of(id)[size_t(p)]) : stride[size_t(p)];
            if (p == 2 && col_down_i) {
                char * da = static_cast<char *>(const_cast<void *>(mats[size_t(p)].aux)) + size_t(slot) * aux_stride[size_t(p)];
                down_jobs.push_back({src + po, src + po + bp, dp, da, bp, aux_stride[size_t(p)]});
                po += (compact ? bp : stride[size_t(p)]) + aux_stride[size_t(p)];
                total_b += bp + aux_stride[size_t(p)];
                continue;
            }
            dsts.push_back(dp); srcs.push_back(src + po); bytes.push_back(bp);
            po += compact ? bp : stride[size_t(p)];
            total_b += bp;
            if (aux_stride[size_t(p)]) {
                char * da = static_cast<char *>(const_cast<void *>(mats[size_t(p)].aux)) + size_t(slot) * aux_stride[size_t(p)];
                dsts.push_back(da); srcs.push_back(src + po); bytes.push_back(aux_stride[size_t(p)]);
                po += aux_stride[size_t(p)];
                total_b += aux_stride[size_t(p)];
            }
        }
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
