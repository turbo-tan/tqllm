// Lazy-growing CUDA VMM KV cache + dynamic expert bank shrink/regrow for NemoChonk.
#include "nemochonk_cuda_impl.hpp"

#include "device_free_cuda.hpp"
#include "expert_bank_plan.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace tqllm {

size_t NemoChonkKv::grans_for(int side, size_t rows) const noexcept {
    if (!vmm_mem || !vmm_row[side] || !vmm_gran) return 0u;
    return std::min(vmm_total_grans[side], (rows * vmm_row[side] + vmm_gran - 1u) / vmm_gran);
}

void NemoChonkKv::reset() noexcept {
    store.reset();
    pool.reset();
    if (vmm_mem) {
        for (int l = 0; l < vmm_layers; ++l) {
            for (int side = 0; side < 2; ++side) {
                const size_t idx = size_t(l) * 2u + size_t(side);
                if (idx < vmm_base.size() && vmm_base[idx]) {
                    vmm_mem->unreserve(vmm_base[idx], vmm_total_grans[side] * vmm_gran);
                }
            }
        }
    }
    vmm_base.clear();
    vmm_mem = nullptr;
    vmm_layers = 0;
    vmm_max_rows = 0;
    vmm_init_rows = 0;
    vmm_gran = 0;
    vmm_row[0] = vmm_row[1] = 0;
    vmm_total_grans[0] = vmm_total_grans[1] = 0;
    vmm_mapped_grans[0] = vmm_mapped_grans[1] = 0;
}

void * NemoChonkKv::base(int layer, bool key) const {
    if (vmm_mem) {
        const size_t idx = size_t(layer) * 2u + size_t(key ? 0 : 1);
        return idx < vmm_base.size() ? vmm_base[idx] : nullptr;
    }
    return store ? store->base(layer, key) : nullptr;
}

size_t NemoChonkKv::mapped_bytes() const noexcept {
    if (vmm_mem) {
        return size_t(vmm_layers) * (vmm_mapped_grans[0] + vmm_mapped_grans[1]) * vmm_gran;
    }
    return pool ? pool->bytes(KvTier::device) : 0u;
}

size_t NemoChonkKv::full_bytes() const noexcept {
    if (vmm_mem) {
        return size_t(vmm_layers) * (vmm_total_grans[0] + vmm_total_grans[1]) * vmm_gran;
    }
    return pool ? pool->bytes(KvTier::device) : 0u;
}

size_t NemoChonkKv::bytes_needed_for(int end_rows) const noexcept {
    if (!vmm_mem || end_rows <= 0) return 0u;
    const size_t rows = size_t(std::min(end_rows, vmm_max_rows));
    size_t need = 0;
    for (int side = 0; side < 2; ++side) {
        const size_t want = grans_for(side, rows);
        if (want > vmm_mapped_grans[side]) {
            need += (want - vmm_mapped_grans[side]) * size_t(vmm_layers) * vmm_gran;
        }
    }
    return need;
}

bool NemoChonkKv::can_shrink_to(int keep_rows) const noexcept {
    if (!vmm_mem) return false;
    const size_t rows = size_t(std::clamp(keep_rows, vmm_init_rows, vmm_max_rows));
    for (int side = 0; side < 2; ++side) {
        if (!vmm_row[side]) continue;
        if (vmm_mapped_grans[side] > grans_for(side, rows)) return true;
    }
    return false;
}

void NemoChonkKv::unmap_above(size_t target_g0, size_t target_g1) noexcept {
    if (!vmm_mem) return;
    const size_t targets[2] = {target_g0, target_g1};
    for (int side = 0; side < 2; ++side) {
        if (!vmm_row[side] || vmm_mapped_grans[side] <= targets[side]) continue;
        for (size_t g = vmm_mapped_grans[side]; g-- > targets[side];) {
            for (int l = 0; l < vmm_layers; ++l) {
                char * b = static_cast<char *>(vmm_base[size_t(l) * 2u + size_t(side)]);
                if (b) vmm_mem->unmap(b + g * vmm_gran, vmm_gran);
            }
        }
        vmm_mapped_grans[side] = targets[side];
    }
}

void NemoChonkKv::ensure_mapped(int end_rows) {
    if (!vmm_mem || end_rows <= 0) return;
    const size_t rows = size_t(std::min(end_rows, vmm_max_rows));
    size_t want[2] = {vmm_mapped_grans[0], vmm_mapped_grans[1]};
    for (int side = 0; side < 2; ++side) {
        if (!vmm_row[side]) continue;
        want[side] = std::max(vmm_mapped_grans[side], grans_for(side, rows));
    }
    if (want[0] == vmm_mapped_grans[0] && want[1] == vmm_mapped_grans[1]) return;

    struct MappedGran { int l; int side; size_t g; };
    std::vector<MappedGran> added;
    added.reserve(size_t(vmm_layers) * ((want[0] - vmm_mapped_grans[0]) + (want[1] - vmm_mapped_grans[1])));
    for (int side = 0; side < 2; ++side) {
        if (!vmm_row[side]) continue;
        for (size_t g = vmm_mapped_grans[side]; g < want[side]; ++g) {
            for (int l = 0; l < vmm_layers; ++l) {
                char * b = static_cast<char *>(vmm_base[size_t(l) * 2u + size_t(side)]);
                if (!vmm_mem->map(b + g * vmm_gran, vmm_gran, KvTier::device)) {
                    for (size_t i = added.size(); i-- > 0;) {
                        char * rb = static_cast<char *>(vmm_base[size_t(added[i].l) * 2u + size_t(added[i].side)]);
                        vmm_mem->unmap(rb + added[i].g * vmm_gran, vmm_gran);
                    }
                    throw std::runtime_error("nemochonk: out of memory growing lazy VMM KV cache");
                }
                added.push_back({l, side, g});
            }
        }
    }
    vmm_mapped_grans[0] = want[0];
    vmm_mapped_grans[1] = want[1];
}

size_t NemoChonkKv::shrink_to_rows(int keep_rows) noexcept {
    if (!vmm_mem) return 0u;
    const size_t before = mapped_bytes();
    const size_t rows = size_t(std::clamp(keep_rows, vmm_init_rows, vmm_max_rows));
    unmap_above(grans_for(0, rows), grans_for(1, rows));
    return before - mapped_bytes();
}

void NemoChonkKv::init(KvMemory & mem, int layers, int rows, size_t key_row, size_t value_row, int init_rows) {
    reset();
    const size_t gran = mem.granule();
    if (gran > 0 && layers > 0 && rows > 0 && key_row > 0 && init_rows > 0 && init_rows < rows) {
        const size_t row_sz[2] = {key_row, value_row};
        size_t tot_g[2] = {0, 0}, ini_g[2] = {0, 0};
        for (int side = 0; side < 2; ++side) {
            if (!row_sz[side]) continue;
            tot_g[side] = (size_t(rows) * row_sz[side] + gran - 1u) / gran;
            ini_g[side] = std::min(tot_g[side], (size_t(init_rows) * row_sz[side] + gran - 1u) / gran);
        }
        if (tot_g[0] > ini_g[0] || tot_g[1] > ini_g[1]) {
            vmm_mem = &mem;
            vmm_layers = layers;
            vmm_max_rows = rows;
            vmm_init_rows = init_rows;
            vmm_gran = gran;
            vmm_row[0] = row_sz[0];
            vmm_row[1] = row_sz[1];
            vmm_total_grans[0] = tot_g[0];
            vmm_total_grans[1] = tot_g[1];
            vmm_mapped_grans[0] = vmm_mapped_grans[1] = 0;
            try {
                vmm_base.assign(size_t(layers) * 2u, nullptr);
                for (int l = 0; l < layers; ++l) {
                    for (int side = 0; side < 2; ++side) {
                        if (!tot_g[side]) continue;
                        void * va = mem.reserve(tot_g[side] * gran);
                        if (!va) throw std::runtime_error("nemochonk: out of memory reserving lazy VMM KV address range");
                        vmm_base[size_t(l) * 2u + size_t(side)] = va;
                    }
                }
                ensure_mapped(init_rows);
                return;
            } catch (...) {
                reset();
                throw;
            }
        }
    }
    pool = std::make_unique<KvPool>(mem, KvGeometry{layers, key_row, value_row, rows}, 1, 0);
    store = kv_store_policy("flat")->make(*pool, rows);
    if (!store->reserve(rows)) throw std::runtime_error("nemochonk: could not reserve flat KV");
}

size_t NemoChonkCuda::remaining_lazy_vram_pad(uint32_t horizon, bool include_verify_snaps) const noexcept {
    size_t pad = 0;
    if (include_verify_snaps && !gdp_states.empty() && !verify_snapshots_ready) {
        pad += gdp_states.size() * gdp_verify_snapshot_bytes_per_layer(cfg);
    }
    if (!attn_caches.empty() && capacity > uint32_t(cfg.idx_top_k)) {
        const bool lazy_kv = dsa_kv.lazy() || dsa_ik_kv.lazy();
        const uint32_t seq_h = std::min<uint32_t>(capacity, std::max(position, horizon));
        const size_t want_elems = lazy_kv
            ? nemochonk_indexer_scores_elems(std::min(chunk, kNemoChonkIdxChunk),
                                             int(std::max<uint32_t>(1u, seq_h)),
                                             capacity, chunk, kNemoChonkIdxChunk, true)
            : (size_t(std::min(chunk, kNemoChonkIdxChunk)) * size_t(capacity));
        const size_t want_b = want_elems * sizeof(float);
        const size_t have_b = dsa_idx_scores_cap * sizeof(float);
        if (want_b > have_b) pad += want_b - have_b;
    }
    if (host_tier && !host_tier_fitted_once) {
        pad += host_tier_vram_overhead_b;
    }
    if (bank && !moe_slot_bytes.empty()) {
        size_t n_unbuilt = 0;
        for (int mi = 0; mi < n_local_moe; ++mi) {
            if (size_t(mi) < moe_slot_bytes.size() && moe_slot_bytes[size_t(mi)] > 0 && !bank->bank_ready(mi)) {
                ++n_unbuilt;
            }
        }
        pad += n_unbuilt * kExpertBankMaxPadding;
    }
    return pad;
}

size_t NemoChonkCuda::sw_borrow_pad(uint32_t horizon, bool protect_unbuilt_tiers) const noexcept {
    const size_t unbuilt_b = unbuilt_planned_bytes();
    const size_t base_keep = (protect_unbuilt_tiers && unbuilt_b > 0u)
        ? std::max(bank_keep_free, kNemoChonkMinDecodeReserve)
        : nemochonk_indexer_shrink_keep(bank_keep_free, kNemoChonkMinDecodeReserve);
    return unbuilt_b + remaining_lazy_vram_pad(horizon, /*include_verify_snaps=*/false) +
           std::max(base_keep, shared_floor_b());
}

const WeightFormat * NemoChonkCuda::sw_layer_a8_format(int moe_idx) const noexcept {
    if (moe_idx < 0 || size_t(moe_idx) >= moe_a8_in_desc.size()) return nullptr;
    const auto & d = moe_a8_in_desc[size_t(moe_idx)];
    if (!d.meta || !d.fmt || !d.fmt->has_expert_a8() || !d.fmt->has_expert_a8_shared_row_map() ||
        d.fmt->runtime_expert_format() != d.fmt) {
        return nullptr;
    }
    return d.fmt;
}

const WeightFormat * NemoChonkCuda::sw_shared_a8_format(bool & all_banked_moe_a8) const noexcept {
    all_banked_moe_a8 = false;
    if (!bank) return nullptr;
    const WeightFormat * sw_a8_wf = nullptr;
    bool all_match = true;
    for (int blk = lo; blk < hi; ++blk) {
        const auto & lw = local[size_t(blk - lo)];
        if (!lw.has_moe || lw.float_experts[0].p) continue;
        const WeightFormat * fmt = sw_layer_a8_format(lw.moe_idx);
        if (fmt) {
            if (!sw_a8_wf) sw_a8_wf = fmt;
            else if (sw_a8_wf != fmt) all_match = false;
        } else {
            all_match = false;
        }
    }
    all_banked_moe_a8 = (sw_a8_wf != nullptr) && all_match;
    return sw_a8_wf;
}

size_t NemoChonkCuda::sw_in_vram_ext_scr_est() const noexcept {
    if (!can_borrow_ext_scratch()) return 0u;
    return size_t(nemochonk_super_ext_scratch_bytes(
        std::min(sw_transient_slots, kNemoChonkInVramExtScrCapSlots), uint64_t(max_moe_slot_bytes)));
}

bool NemoChonkCuda::scan_super_moe(bool & local_has_partial, size_t * unbuilt_bank_b) const {
    local_has_partial = false;
    if (unbuilt_bank_b) *unbuilt_bank_b = 0;
    auto add_unbuilt = [&](int mi) {
        if (unbuilt_bank_b && mi >= 0 && !bank->bank_ready(mi) &&
            size_t(mi) < moe_slot_bytes.size() && moe_slot_bytes[size_t(mi)] > 0) {
            *unbuilt_bank_b += moe_bank_bytes(mi, bank->slots(mi)) + kExpertBankMaxPadding;
        }
    };
    for (int blk = lo; blk < hi; ++blk) {
        const auto & w = local[size_t(blk - lo)];
        if (!w.has_moe) continue;
        if (w.float_experts[0].p != nullptr || !bank) return false;
        const int mi = w.moe_idx;
        if (mi < 0 || size_t(mi) >= moe_res_first_eligible.size() || !moe_res_first_eligible[size_t(mi)])
            return false;
        if (bank->slots(mi) < cfg.n_expert) local_has_partial = true;
        add_unbuilt(mi);
    }
    if (mtp.loaded && mtp.layer.has_moe && !mtp.layer.float_experts[0].p && bank) add_unbuilt(mtp.layer.moe_idx);
    return true;
}

bool NemoChonkCuda::has_ready_partial_trunk_bank() const noexcept {
    if (!bank) return false;
    for (int blk = lo; blk < hi; ++blk) {
        const auto & lw = local[size_t(blk - lo)];
        if (!lw.has_moe || lw.float_experts[0].p) continue;
        const int mi = lw.moe_idx;
        if (mi >= 0 && size_t(mi) < moe_slot_bytes.size() && moe_slot_bytes[size_t(mi)] > 0u &&
            bank->bank_ready(mi) && bank->slots(mi) < cfg.n_expert) {
            return true;
        }
    }
    return false;
}

size_t NemoChonkCuda::unbuilt_floor_bytes() const noexcept {
    if (!bank || moe_slot_bytes.empty() || moe_floor_slots.empty()) return 0u;
    size_t bytes = 0;
    for (int mi = 0; mi < n_local_moe; ++mi) {
        if (size_t(mi) < moe_slot_bytes.size() && size_t(mi) < moe_floor_slots.size() &&
            moe_slot_bytes[size_t(mi)] > 0 && !bank->bank_ready(mi)) {
            bytes += moe_bank_bytes(mi, std::min(moe_floor_slots[size_t(mi)], bank->slots(mi)));
        }
    }
    return bytes;
}

size_t NemoChonkCuda::unbuilt_planned_bytes() const noexcept {
    if (!bank || moe_slot_bytes.empty()) return 0u;
    size_t bytes = 0;
    for (int mi = 0; mi < n_local_moe; ++mi) {
        if (size_t(mi) < moe_slot_bytes.size() && moe_slot_bytes[size_t(mi)] > 0 && !bank->bank_ready(mi)) {
            bytes += moe_bank_bytes(mi, bank->slots(mi));
        }
    }
    return bytes;
}

void NemoChonkCuda::cap_unbuilt_to_free() {
    if (!bank || bank_budget_explicit || moe_slot_bytes.empty()) return;
    std::vector<LayerBankBytes> unbuilt(moe_slot_bytes.size());
    std::vector<int> cur_caps(moe_slot_bytes.size(), 0);
    bool any_unbuilt = false;
    size_t planned_b = 0;
    for (int mi = 0; mi < n_local_moe; ++mi) {
        if (size_t(mi) < moe_slot_bytes.size() && moe_slot_bytes[size_t(mi)] > 0 && !bank->bank_ready(mi)) {
            unbuilt[size_t(mi)] = moe_bank[size_t(mi)];
            cur_caps[size_t(mi)] = bank->slots(mi);
            planned_b += unbuilt[size_t(mi)].at(cur_caps[size_t(mi)]);
            any_unbuilt = true;
        }
    }
    if (!any_unbuilt) return;
    const size_t keep = std::max(bank_keep_free, kNemoChonkMinDecodeReserve) + remaining_lazy_vram_pad();
    size_t fr = device_free_bytes();
    size_t avail_unbuilt = fr > keep ? fr - keep : 0u;
    if (planned_b > avail_unbuilt) {
        trim_cuda_mempool();
        fr = device_free_bytes();
        avail_unbuilt = fr > keep ? fr - keep : 0u;
    }
    const auto next_caps = nemochonk_cap_unbuilt_slots_with_floor(
        avail_unbuilt, cur_caps, unbuilt, moe_vram_spread, moe_floor_slots, cfg.n_expert_used, cfg.n_expert);
    bank->cap_unbuilt_layers(next_caps);
    if (preload_initialized && !preload_paused) {
        refresh_preload_state_local(/*reset_cursor=*/false);
    }
}

void NemoChonkCuda::ensure_kv_mapped(int end_rows) {
    if ((!dsa_kv.lazy() && !dsa_ik_kv.lazy()) || end_rows <= 0) return;
    const int clamped = std::min(end_rows, int(capacity));
    const size_t min_need = dsa_kv.bytes_needed_for(clamped) + dsa_ik_kv.bytes_needed_for(clamped);
    if (min_need == 0) return;

    const NemoChonkScopedDevice dev_guard(owner_dev);
    const int step_rows = std::min(
        int(capacity),
        ((clamped + kNemoChonkLazyKvStepRows - 1) / kNemoChonkLazyKvStepRows) * kNemoChonkLazyKvStepRows);
    const size_t step_need = dsa_kv.bytes_needed_for(step_rows) + dsa_ik_kv.bytes_needed_for(step_rows);

    auto map_pair = [&](int target_rows) {
        const size_t prev_g0 = dsa_kv.vmm_mapped_grans[0];
        const size_t prev_g1 = dsa_kv.vmm_mapped_grans[1];
        dsa_kv.ensure_mapped(target_rows);
        try {
            dsa_ik_kv.ensure_mapped(target_rows);
        } catch (...) {
            dsa_kv.unmap_above(prev_g0, prev_g1);
            throw;
        }
        kv_bytes_total = gdp_state_bytes_total + dsa_kv.mapped_bytes() + dsa_ik_kv.mapped_bytes();
    };

    auto try_grow = [&](int target_rows, size_t need_bytes) -> bool {
        try {
            const size_t reserve = std::max(bank_keep_free, kNemoChonkMinDecodeReserve) +
                                   remaining_lazy_vram_pad() + unbuilt_floor_bytes();
            size_t fr = device_free_bytes();
            if (fr < need_bytes + reserve) {
                trim_cuda_mempool();
                fr = device_free_bytes();
            }
            if (bank && fr < need_bytes + reserve) {
                synchronize();
                nemochonk_shrink_banks_to_free(need_bytes + reserve, moe_floor_slots,
                                               std::max(cfg.n_expert_used, kv_bank_floor_slots),
                                               [&] { return device_free_bytes(); },
                                               [&](auto &&... args) { return banks().shrink(args...); });
                require_usable();
            }
            require_vram_room(need_bytes, "NemoChonk K/V");
            map_pair(target_rows);
            cap_unbuilt_to_free();
            return true;
        } catch (...) {
            if (unusable) throw;
            return false;
        }
    };

    if (step_rows > clamped && step_need > min_need && try_grow(step_rows, step_need)) return;
    if (try_grow(clamped, min_need)) return;
    if (bank) {
        synchronize();
        const size_t fr = device_free_bytes();
        const size_t min_keep = size_t(64) << 20;
        if (fr < min_need + min_keep) {
            (void)banks().shrink((min_need + min_keep) - fr, cfg.n_expert_used);
            require_usable();
        }
    }
    require_vram_room(min_need, "NemoChonk K/V");
    map_pair(clamped);
    cap_unbuilt_to_free();
}

void NemoChonkCuda::shrink_kv_and_regrow(int keep_rows) {
    if (!dsa_kv.lazy() && !dsa_ik_kv.lazy()) return;
    const int target_rows = std::max(
        kNemoChonkLazyKvInitRows,
        std::min(int(capacity),
                 keep_rows <= kNemoChonkLazyKvInitRows
                     ? kNemoChonkLazyKvInitRows
                     : ((keep_rows + kNemoChonkLazyKvStepRows - 1) / kNemoChonkLazyKvStepRows) *
                           kNemoChonkLazyKvStepRows));
    if (!dsa_kv.can_shrink_to(target_rows) && !dsa_ik_kv.can_shrink_to(target_rows)) return;
    const NemoChonkScopedDevice dev_guard(owner_dev);
    synchronize();
    const size_t freed = dsa_kv.shrink_to_rows(target_rows) + dsa_ik_kv.shrink_to_rows(target_rows);
    kv_bytes_total = gdp_state_bytes_total + dsa_kv.mapped_bytes() + dsa_ik_kv.mapped_bytes();
    if (freed > 0 && bank) {
        if (bank_owner && !bank_owner->lent().empty()) {
            return_device_memory();
        }
        const size_t keep = std::max(bank_keep_free, kNemoChonkMinDecodeReserve) +
                            remaining_lazy_vram_pad() + unbuilt_floor_bytes();
        const std::vector<int> skip = bank_owner ? bank_owner->lent_layers() : std::vector<int>{};
        bank->set_background_fill(preload_initialized);  // the preload below loads the missing experts between requests
        if (bank->needs_regrow(keep, skip)) {
            (void)banks().regrow(keep, skip);
            require_usable();
            cap_unbuilt_to_free();
        }
        if (preload_initialized) {
            refresh_preload_state_local(/*reset_cursor=*/true);
            if (has_actionable_idle_work()) {
                cluster_preload_pending.store(true, std::memory_order_release);
            }
        }
    }
}

}  // namespace tqllm
