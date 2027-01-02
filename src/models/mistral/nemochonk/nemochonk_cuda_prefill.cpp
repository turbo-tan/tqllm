// Layer-outer super-window prefill for NemoChonk (reduces NVMe/PCIe cold-expert reloads by up to 32x).
#include "nemochonk_cuda_impl.hpp"
#include "nemochonk_super_work.hpp"
#include "routed_work.hpp"

#include "common_kernels.cuh"
#include "debug.hpp"
#include "device_caps.hpp"
#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "expert_bank_plan.hpp"
#include "expert_heat_policy.hpp"
#include "moe_common.cuh"
#include "nemochonk_kernels.cuh"
#include "prefill_observer.hpp"
#include "quant_kernels.cuh"
#include "staged_waves.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tqllm {
namespace {

using namespace tqllm_cuda;

using nemochonk_detail::SuperExtPinGuard;
using nemochonk_detail::SuperReadIntoGuard;
using nemochonk_detail::NemoChonkSuperWork;

void erase_masked(std::vector<int> & v, const std::vector<uint8_t> & mask) {
    v.erase(std::remove_if(v.begin(), v.end(), [&](int e) { return mask[size_t(e)] != 0u; }), v.end());
}

}  // namespace

bool NemoChonkCuda::prompt_wants_super_window(int total) const {
    if (total < kNemoChonkSuperMinSingleChunkNvme || !has_bf16()) return false;
    bool local_has_partial = false;
    const bool can_super = scan_super_moe(local_has_partial);
    const bool offload = sw_host_tier_offload();
    const bool local_want_multi = local_has_partial && (!host_tier_enabled_in_bank || offload);
    const int min_single = nemochonk_super_min_single_chunk(fitq2_experts, host_tier_partial_ram || host_tier_scan_bypass);
    const bool local_want_single = local_has_partial && sw_nvme_wave_slots() > 0 && total >= min_single;
    const bool local_want = (total > chunk) ? local_want_multi : local_want_single;
    if (!tp || tp->world() <= 1) return can_super && local_want;
    struct Vote { int32_t can; int32_t want; };
    const Vote mine{can_super ? 1 : 0, local_want ? 1 : 0};
    std::vector<Vote> all(size_t(tp->world()));
    tp->ctl_all_gather(&mine, all.data(), sizeof(Vote));
    bool all_can = true, any_want = false;
    for (const auto & v : all) {
        if (!v.can) all_can = false;
        if (v.want) any_want = true;
    }
    return all_can && any_want;
}

int NemoChonkCuda::choose_super_window(int total, std::vector<int> * pass_widths) const {
    if (pass_widths) pass_widths->clear();
    if (total < kNemoChonkSuperMinSingleChunkNvme || !has_bf16()) return 0;

    bool local_has_partial = false;
    size_t unbuilt_bank_b = 0;
    const bool can_super = scan_super_moe(local_has_partial, &unbuilt_bank_b);

    size_t lazy_idx_b = 0;
    if (!attn_caches.empty() && capacity > uint32_t(cfg.idx_top_k)) {
        const size_t idx_horizon = (dsa_kv.lazy() || dsa_ik_kv.lazy())
            ? size_t(std::min<uint32_t>(capacity, std::max<uint32_t>(uint32_t(kNemoChonkLazyKvInitRows), position + uint32_t(total))))
            : size_t(capacity);
        const size_t want_idx = size_t(std::min(chunk, kNemoChonkIdxChunk)) * idx_horizon;
        if (dsa_idx_scores_cap < want_idx) lazy_idx_b = want_idx * sizeof(float);
    }

    // Activate layer-outer super-window when cold experts spill to NVMe/disk OR when VRAM holds < 60% of
    // experts under HostTier (avoiding M-fold PCIe/CPU expert re-transfers across multi-chunk prompts).
    // When VRAM holds >= 60% and 100% live in pinned RAM (e.g. Nano 95B on 2x 3090), chunked prefill stays faster.
    const bool local_needs_super = local_has_partial && (!host_tier_enabled_in_bank || sw_host_tier_offload());

    const size_t free_vram = device_free_bytes();
    const size_t local_ranks = size_t(std::max(1, tp ? tp->local_ranks() : 1));
    const size_t avail_host = host_available_ram_bytes() / local_ranks;
    const bool multi_gpu = tp && tp->world() > 1;
    const int max_win = super_max_win;

    const size_t max_slot_b = max_moe_slot_bytes;
    const size_t stride_est = max_slot_b ? ((max_slot_b + 4095u) & ~size_t(4095u)) : 0u;
    const int wave_slots = sw_nvme_wave_slots();
    const int scr_half_est = (host_tier_partial_ram || host_tier_scan_bypass) ? wave_slots : 0;
    const int target_wave = (scr_half_est > 0 && stride_est > 0)
                                ? std::max(scr_half_est, 24)
                                : 0;
    const bool have_nvme_ring = (target_wave > 0 && sw_cache.nvme_holds(target_wave, stride_est));
    const bool have_min_nvme_ring = (scr_half_est > 0 && sw_cache.nvme_holds(scr_half_est, stride_est));
    const uint64_t nvme_ring_b = (target_wave > 0 && !have_nvme_ring)
                                     ? 2u * uint64_t(target_wave) * uint64_t(stride_est)
                                     : 0u;
    const uint64_t nvme_min_ring_b = (scr_half_est > 0 && !have_min_nvme_ring)
                                         ? 2u * uint64_t(scr_half_est) * uint64_t(stride_est)
                                         : 0u;
    const bool single_mode = (total <= chunk);
    const int min_single = nemochonk_super_min_single_chunk(fitq2_experts, host_tier_partial_ram || host_tier_scan_bypass);
    const bool local_wants_single = single_mode && local_has_partial && wave_slots > 0 && total >= min_single;

    const uint32_t sw_horizon = uint32_t(std::min<uint64_t>(uint64_t(capacity), uint64_t(position) + uint64_t(total)));
    size_t kv_grow_b = 0;
    uint64_t in_vram_base_pad = 0u, in_vram_ext_scr_b = 0u, meta_add_b = 0u, cached_ids_elems = 0u;
    bool all_a8 = false;
    int in_vram_cap_w = 0;
    if (can_super && shared_floor_b() == 0u) {
        if (dsa_kv.lazy() || dsa_ik_kv.lazy()) {
            const int clamped_h = int(std::min<uint32_t>(sw_horizon, capacity));
            const int step_rows = std::min(
                int(capacity),
                ((clamped_h + kNemoChonkLazyKvStepRows - 1) / kNemoChonkLazyKvStepRows) * kNemoChonkLazyKvStepRows);
            kv_grow_b = dsa_kv.bytes_needed_for(step_rows) + dsa_ik_kv.bytes_needed_for(step_rows);
        }
        in_vram_base_pad = nemochonk_sat_add_u64(
            uint64_t(unbuilt_planned_bytes()),
            uint64_t(remaining_lazy_vram_pad(sw_horizon, /*include_verify_snaps=*/false)));
        in_vram_ext_scr_b = uint64_t(sw_in_vram_ext_scr_est());
        (void)sw_shared_a8_format(all_a8);
        in_vram_cap_w = single_mode ? total : std::min({total, max_win, kNemoChonkInVramStreamsMaxTokens});
        const int in_vram_eff_c = std::min(chunk, std::max(1, in_vram_cap_w));
        const uint64_t meta_ints = nemochonk_super_meta_ints(cfg.n_expert, in_vram_eff_c, std::max(1, cfg.n_expert_used));
        for (int b = 0; b < 4; ++b) {
            if (uint64_t(sw_cache.meta[size_t(b)].host.size()) < meta_ints) {
                meta_add_b = nemochonk_sat_add_u64(meta_add_b, nemochonk_sat_mul_u64(meta_ints, sizeof(int)));
            }
        }
        cached_ids_elems = uint64_t(sw_cache.pinned_ids.size());
    }

    auto compute_local_w = [&](size_t fv) {
        const size_t eff_free_vram = fv > (unbuilt_bank_b + lazy_idx_b) ? (fv - unbuilt_bank_b - lazy_idx_b) : 0;
        auto try_win = [&](uint64_t ring_b, bool single) {
            return nemochonk_choose_super_window(total, chunk, max_win, cfg.hidden, cfg.hc_mult,
                                                 cfg.moe_latent_dim, cfg.n_expert_used,
                                                 uint64_t(eff_free_vram), uint64_t(avail_host),
                                                 cfg.n_expert, ring_b,
                                                 /*allow_single_chunk=*/single,
                                                 /*single_chunk_in_vram=*/single,
                                                 shared_floor_b());
        };
        int w = try_win(nvme_ring_b, single_mode);
        if (w == 0 && nvme_min_ring_b < nvme_ring_b) w = try_win(nvme_min_ring_b, single_mode);
        if (w == 0 && nvme_ring_b > 0 && !single_mode) {
            // Optional NVMe staging falls back cleanly on OOM; never force tight-RAM hosts out of multi-chunk super-window.
            w = try_win(0u, false);
        }
        if (can_super && shared_floor_b() == 0u && w < in_vram_cap_w) {
            const size_t fv_post_kv = fv > kv_grow_b ? (fv - kv_grow_b) : 0u;
            const int vram_w = nemochonk_choose_in_vram_super_window(
                total, chunk, max_win, cfg.hidden, cfg.hc_mult, cfg.moe_latent_dim, cfg.n_expert_used,
                uint64_t(fv_post_kv), in_vram_base_pad, in_vram_ext_scr_b,
                cfg.n_expert, all_a8, single_mode,
                uint64_t(avail_host), meta_add_b, cached_ids_elems, uint64_t(shared_floor_b()));
            if (vram_w > w) w = vram_w;
        }
        return w;
    };
    int local_w = can_super ? compute_local_w(free_vram) : 0;
    // Reclaim retained cudaMallocAsync pool memory only when VRAM (not host RAM) clamped `local_w`.
    if (can_super && local_w < std::min(total, max_win) &&
        compute_local_w(std::numeric_limits<size_t>::max()) > local_w) {
        trim_cuda_mempool();
        const size_t refreshed = device_free_bytes();
        if (refreshed > free_vram) local_w = compute_local_w(refreshed);
    }

    bool local_warm = can_super;
    int local_cov_pct = 0;
    if (local_warm && !single_mode && multi_gpu) {
        const bool no_tier_partial = local_has_partial && !host_tier_enabled_in_bank;
        const bool nvme_spill = host_tier_partial_ram || host_tier_scan_bypass;
        // Skip optional multi-pass split without HostTier (would double full mmap/disk sweeps), on slow storage
        // (< 0.5 GB/s), or under deep NVMe spill (< 50% VRAM+HostTier coverage) where NVMe dominates GPU overlap.
        if (no_tier_partial || (nvme_spill && disk_gbps < 0.5)) {
            local_warm = false;
        } else if (!nvme_spill) {
            local_cov_pct = 100;
        } else if (host_tier_total_experts_b > 0) {
            uint64_t tier_tot_b = 0;
            if (host_tier && host_tier_enabled_in_bank) {
                for (int mi = 0; mi < n_local_moe; ++mi) {
                    if (host_tier->has_layer(mi)) tier_tot_b += uint64_t(host_tier->block_bytes(mi)) * uint64_t(cfg.n_expert);
                }
            }
            const uint64_t tot_b = std::max<uint64_t>(uint64_t(host_tier_total_experts_b), tier_tot_b);
            const uint64_t raw_vram_b = current_vram_bank_bytes();
            const uint64_t vram_b = (tot_b > uint64_t(host_tier_total_experts_b))
                                        ? std::min(tot_b, uint64_t(double(raw_vram_b) * (double(tot_b) / double(host_tier_total_experts_b))))
                                        : raw_vram_b;
            const uint64_t ht_att_b = (host_tier && host_tier_enabled_in_bank)
                                          ? uint64_t(host_tier->attached_chunks()) * uint64_t(host_tier->chunk_bytes())
                                          : 0u;
            const uint64_t cov_b = vram_b + ht_att_b;
            // Cap at 99 under active nvme_spill so 100 strictly denotes 0%-NVMe full-RAM residency.
            local_cov_pct = (cov_b >= tot_b) ? 99 : std::min(99, int((cov_b * 100u) / tot_b));
            if (local_cov_pct < 50) local_warm = false;
        } else {
            local_warm = false;
        }
        size_t ht_res_sum = 0, ht_share_sum = 0;
        for (int blk = lo; blk < hi && local_warm; ++blk) {
            const auto & lw = local[size_t(blk - lo)];
            if (!lw.has_moe || lw.float_experts[0].p) continue;
            const int mi = lw.moe_idx;
            if (!bank || !bank->bank_ready(mi)) { local_warm = false; break; }
            if (host_tier_enabled_in_bank && host_tier && host_tier->has_layer(mi)) {
                const int need = std::max(0, cfg.n_expert - bank->slots(mi));
                const int sh = std::min(host_tier->layer_blocks_share(mi), need);
                if (sh > 0) {
                    ht_share_sum += size_t(sh);
                    ht_res_sum += size_t(std::min(host_tier->layer_resident(mi), sh));
                }
            }
        }
        if (ht_share_sum > 0 && ht_res_sum * 10u < ht_share_sum * 7u) local_warm = false;
    }

    int world_ranks = 1;
    bool all_warm = false;
    int min_cov_pct = 100;
    int cap = 0;
    if (!multi_gpu) {
        if (single_mode) cap = (local_wants_single && local_w >= min_single) ? local_w : 0;
        else cap = (local_needs_super && local_w > chunk) ? local_w : 0;
    } else {
        world_ranks = tp->world();
        struct SuperVote { int32_t max_w; int32_t want; int32_t want_single; int32_t warm; int32_t cov_pct; };
        const SuperVote mine{int32_t(local_w), local_needs_super ? 1 : 0, local_wants_single ? 1 : 0,
                             local_warm ? 1 : 0, int32_t(local_cov_pct)};
        std::vector<SuperVote> all(static_cast<size_t>(world_ranks));
        tp->ctl_all_gather(&mine, all.data(), sizeof(SuperVote));
        std::vector<int32_t> widths{int32_t(total)};
        bool any_want = false, any_want_single = false;
        all_warm = true;
        for (const auto & v : all) {
            widths.push_back(v.max_w);
            if (v.want != 0) any_want = true;
            if (v.want_single != 0) any_want_single = true;
            if (v.warm == 0) all_warm = false;
            min_cov_pct = std::min(min_cov_pct, int(v.cov_pct));
        }
        if (single_mode) cap = any_want_single ? agreed_prefill_window(widths, kNemoChonkSuperMinSingleChunkNvme - 1) : 0;
        else cap = any_want ? agreed_prefill_window(widths, chunk) : 0;
    }
    if (single_mode) {
        if (pass_widths && cap > 0) *pass_widths = {cap};
        return cap;
    }
    if (!pass_widths) return cap;
    *pass_widths = nemochonk_plan_super_passes(total, chunk, cap, world_ranks, all_warm,
                                               nemochonk_super_pipeline_min_tokens(min_cov_pct));
    return pass_widths->empty() ? 0 : total;
}

uint32_t NemoChonkCuda::prefill_super_window(const uint32_t * ids_all, int wpos_all, int W_all, bool do_sample_all,
                                             bool need_logits_on_rank0, bool client, bool ingest_mtp,
                                             uint32_t full_total, uint32_t cached_tokens,
                                             size_t sys_target, size_t anchor_target,
                                             const std::vector<int> * pass_widths) {
    require_usable();
    if (tp && !tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
    if (W_all <= 0) throw std::invalid_argument("nemochonk: super-window width must be positive");

    std::vector<int> passes;
    if (pass_widths && !pass_widths->empty()) {
        int64_t sum = 0;
        for (int pw : *pass_widths) {
            if (pw <= 0) throw std::invalid_argument("nemochonk: super-window pass width must be positive");
            sum += pw;
        }
        if (sum != W_all) throw std::invalid_argument("nemochonk: super-window pass widths do not sum to W");
        passes = *pass_widths;
    } else {
        passes = {W_all};
    }
    valid = false;
    pending_async_promotes.clear();
    int max_pass_w = *std::max_element(passes.begin(), passes.end());
    int max_pass_subs = (max_pass_w + chunk - 1) / chunk + 2;

    // Declare RAII work buffers BEFORE `try` so `catch -> fail() -> drain_streams()` finishes all
    // in-flight CUDA kernels/DMAs before device and pinned-host buffers are freed.
    NemoChonkSuperWork sp;
    try {
        ensure_kv_mapped(wpos_all + W_all);
        const int H = cfg.hidden, S = cfg.hc_mult, L = cfg.moe_latent_dim;
        const int E = cfg.n_expert, K = cfg.n_expert_used, F_max_exp = cfg.max_ff_exp();
        const size_t h_stride = size_t(S) * size_t(H);
        const size_t max_slot_b = max_moe_slot_bytes;
        const int nvme_wave_slots = (host_tier_partial_ram || host_tier_scan_bypass) ? sw_nvme_wave_slots() : 0;

        // Mid-super-window prefix snapshot targets (captured on-the-fly during Pass A / Finalize so
        // `[INST]` / `[/INST]` boundaries never split a super-window into extra NVMe scans).
        const bool has_mid_sys = prompt_cache_on && sys_target > size_t(wpos_all) && sys_target < size_t(wpos_all + W_all);
        const bool has_mid_anchor = prompt_cache_on && anchor_target > size_t(wpos_all) && anchor_target < size_t(wpos_all + W_all);
        if (has_mid_sys) {
            ensure_prefix_snap_buf(pc_sys);
            pc_sys.pos = 0;
            pc_sys.mtp_valid = false;
        }
        if (has_mid_anchor) {
            ensure_prefix_snap_buf(pc_anchor);
            pc_anchor.pos = 0;
            pc_anchor.mtp_valid = false;
        }

        const bool prof_sw = debug_on("profile");
        using SwClock = std::chrono::steady_clock;
        auto sw_ms = [](SwClock::time_point a, SwClock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto t_sw_start = prof_sw ? SwClock::now() : SwClock::time_point{};
        double sw_alloc_ms = 0.0, sw_pass_a_ms = 0.0, sw_pass_a_wait_ms = 0.0, sw_res_ms = 0.0;
        double sw_nvme_wait_ms = 0.0, sw_nvme_gpu_ms = 0.0, sw_ram_gpu_ms = 0.0, sw_cpu_wait_ms = 0.0, sw_fin_ms = 0.0;
        uint64_t sw_res_exps = 0, sw_ram_exps = 0, sw_cpu_exps = 0, sw_nvme_exps = 0, sw_pass_a_nvme_exps = 0;

        bool all_banked_moe_a8 = false;
        const WeightFormat * const sw_a8_wf = sw_shared_a8_format(all_banked_moe_a8);

        // Any pass with max_pass_w <= chunk stays resident in GPU `streams_buf` (zero h_host, zero D2H/H2D bounce).
        // For medium passes (chunk < max_pass_w <= kNemoChonkInVramStreamsMaxTokens), keep streams resident in a
        // temporary VRAM allocation when free VRAM has safe headroom above unbuilt banks, lazy pads, arena, and scratch.
        // If VRAM stream allocation fails and host RAM cannot afford `h_host` fallback, step down pass width in lockstep
        // across ranks so VRAM-only admission can never fall back to an unaffordable host allocation.
        const int local_ranks = std::max(1, tp ? tp->local_ranks() : 1);
        const uint32_t sw_horizon = uint32_t(wpos_all + W_all);
        const size_t sw_lazy_pad = remaining_lazy_vram_pad(sw_horizon, /*include_verify_snaps=*/false);
        const uint64_t in_vram_base_pad = nemochonk_sat_add_u64(uint64_t(unbuilt_planned_bytes()), uint64_t(sw_lazy_pad));
        const uint64_t in_vram_ext_scr = uint64_t(sw_in_vram_ext_scr_est());
        auto try_alloc_vram_streams = [&](int cand_w) -> bool {
            if (cand_w <= chunk) return true;
            if (cand_w > kNemoChonkInVramStreamsMaxTokens) return false;
            const uint64_t need_vram = nemochonk_super_in_vram_total_vram_bytes(
                cand_w, chunk, H, S, L, K, E, all_banked_moe_a8,
                in_vram_base_pad, in_vram_ext_scr, uint64_t(shared_floor_b()));
            if (need_vram == std::numeric_limits<uint64_t>::max()) return false;
            size_t free_v = device_free_bytes();
            if (uint64_t(free_v) <= need_vram) {
                trim_cuda_mempool();
                free_v = device_free_bytes();
            }
            if (uint64_t(free_v) <= need_vram) return false;
            const uint64_t stream_vram_b = nemochonk_super_streams_vram_bytes(cand_w, H, S);
            sp.vram_streams_mem = nemochonk_detail::try_alloc_async(size_t(stream_vram_b), s());
            if (!sp.vram_streams_mem) return false;
            sp.vram_streams = static_cast<float *>(sp.vram_streams_mem.get());
            return true;
        };
        bool in_vram_streams = (max_pass_w <= chunk) || try_alloc_vram_streams(max_pass_w);
        int ok_w = max_pass_w;
        if (!in_vram_streams && max_pass_w > chunk) {
            const uint64_t host_avail_tot = uint64_t(host_available_ram_bytes());
            const uint64_t host_fallback_b = nemochonk_super_prefill_host_bytes(max_pass_w, H, S, K, chunk, 0u, false);
            if (!nemochonk_super_host_fallback_fits(host_fallback_b, host_avail_tot / uint64_t(local_ranks),
                                                    host_avail_tot, uint64_t(shared_floor_b()))) {
                ok_w = nemochonk_super_step_down_vram_streams(
                    max_pass_w, chunk, uint64_t(shared_floor_b()), try_alloc_vram_streams);
                in_vram_streams = true;  // either stepped-down vram_streams or chunk-sized streams_buf (0 B h_host)
            }
        }
        if (tp && tp->world() > 1 && max_pass_w > chunk) {
            const int32_t mine_w = int32_t(ok_w);
            std::vector<int32_t> all_w(size_t(tp->world()), mine_w);
            tp->ctl_all_gather(&mine_w, all_w.data(), sizeof(int32_t));
            ok_w = int(*std::min_element(all_w.begin(), all_w.end()));
        }
        if (ok_w < max_pass_w) {
            passes = nemochonk_split_passes_to_cap(W_all, chunk, ok_w);
            max_pass_w = *std::max_element(passes.begin(), passes.end());
            max_pass_subs = (max_pass_w + chunk - 1) / chunk + 2;
            if (max_pass_w <= chunk) {
                sp.vram_streams_mem.reset();
                sp.vram_streams = nullptr;
                in_vram_streams = true;
            }
        }
        // Allow CPU-lane Pass-B offload up to the partial-RAM super-window cap (async_x_f32_ compacts to active rows).
        bool any_cpu_layer = false;
        if (max_pass_w <= kNemoChonkSuperMaxPartialRam && cpu_exec && host_tier_enabled_in_bank && host_tier) {
            for (int blk = lo; blk < hi; ++blk) {
                const auto & lw = local[size_t(blk - lo)];
                if (lw.has_moe && !lw.float_experts[0].p && cpu_lane_active(lw.moe_idx)) {
                    any_cpu_layer = true;
                    break;
                }
            }
        }

        cudaStream_t copy_s = bank_miss_stream ? bank_miss_stream : (miss_stream ? miss_stream.get() : s());
        cudaStream_t d2h_s = (d2h_stream && d2h_stream.get() != s()) ? d2h_stream.get() : copy_s;
        bool allow_streams_alt = false;
        size_t alt_need_pad = 0;
        if (!in_vram_streams && copy_s != s() && max_pass_subs >= 2) {
            const size_t alt_b = size_t(chunk) * h_stride * sizeof(float);
            const int eff_chunk_est = std::min(max_pass_w, chunk);
            const size_t arena_est = size_t(nemochonk_super_prefill_dev_bytes(
                max_pass_w, L, K, eff_chunk_est * K, E, eff_chunk_est, all_banked_moe_a8));
            const size_t free_v = device_free_bytes();
            alt_need_pad = shared_floor_b() + unbuilt_planned_bytes() + sw_lazy_pad + (size_t(160) << 20);
            if (free_v > alt_need_pad + arena_est + alt_b) allow_streams_alt = true;
        }
        sp.allocate(max_pass_w, chunk, H, S, L, E, K, s(), copy_s, d2h_s, sw_cache, nvme_wave_slots, max_slot_b,
                    in_vram_streams, any_cpu_layer, pinned_cpu_x, max_pass_subs, allow_streams_alt, local_ranks,
                    all_banked_moe_a8 ? sw_a8_wf : nullptr, alt_need_pad, shared_floor_b());
        struct TempDequantScratchGuard {
            __half *& ptr; size_t & elems; __half * orig_ptr; size_t orig_elems;
            MixedExpertCache * cache = nullptr; bool attached_scratch = false;
            ~TempDequantScratchGuard() noexcept {
                if (attached_scratch && cache) cache->detach_external_transient_scratch();
                ptr = orig_ptr; elems = orig_elems;
            }
        } temp_dq_guard{dequant_half, dequant_half_elems, dequant_half, dequant_half_elems, bank.get(), false};
        const bool want_dq = (!dequant_half && dequant_half_max_elems > 0 && max_pass_w > 288);
        const bool want_ext_scr = can_borrow_ext_scratch();
        const size_t borrow_pad = sw_borrow_pad(sw_horizon);
        const bool shared_dq_scratch = sp.borrow_dequant_and_scratch(
            want_dq, dequant_half_max_elems, want_ext_scr, sw_transient_slots, max_slot_b,
            device_free_bytes(), borrow_pad,
            dequant_half, dequant_half_elems, bank.get(), temp_dq_guard.attached_scratch);
        if (any_mmq_experts && sp.batch_cap > 0) {
            const size_t mq_x_b = (L % 128 == 0) ? tqllm_cuda::mmq_act_bytes(sp.batch_cap, L) : 0u;
            const size_t mq_a_b = (F_max_exp % 128 == 0) ? tqllm_cuda::mmq_act_bytes(sp.batch_cap, F_max_exp) : 0u;
            const size_t need_mq_b = std::max(mq_x_b, mq_a_b);
            const int need_tiles = std::max(E, tqllm_cuda::mmq_device_tiles_bound(sp.batch_cap, E, 8));
            sp.attach_mmq_scratch(need_mq_b, need_tiles,
                                  i8_gemm ? static_cast<void *>(i8_gemm->w8()) : nullptr, i8_max_w,
                                  device_free_bytes(), borrow_pad);
        }
        if (sw_a8_wf && !sp.whole_a8.q) {
            sp.attach_whole_a8(sw_a8_wf, max_pass_w, L, device_free_bytes(), borrow_pad, s());
        }
        const bool may_multi_sub = (max_pass_w > chunk) || has_mid_sys || has_mid_anchor;
        if (may_multi_sub && layer_dq_cap_override > 0) {
            const size_t max_layer_dq_b = peak_layer_dq_bytes(hi == cfg.n_layer && mtp.loaded && ingest_mtp);
            if (max_layer_dq_b > 0) {
                const size_t ded_pad = unbuilt_planned_bytes() + remaining_lazy_vram_pad(sw_horizon) +
                                       std::max(bank_keep_free, kNemoChonkMinDecodeReserve);
                sp.attach_layer_dq(max_layer_dq_b, device_free_bytes(), ded_pad,
                                   bank.get(), dequant_half, layer_dq_cap_override);
            }
        }
        const bool async_stream_io =
            (!in_vram_streams && sp.streams_alt != nullptr && (sp.h_host_reg || sp.h_stage_ready) && copy_s != s());
        const bool sw_cpu_ready = any_cpu_layer && sp.h_lat_h && sp.sw_cpu_cap > 0;
        if (prof_sw) sw_alloc_ms = sw_ms(t_sw_start, SwClock::now());
        struct ScopedStreamSlice {
            float *& ref;
            float * orig;
            ScopedStreamSlice(float *& r, float * next) noexcept : ref(r), orig(r) { ref = next; }
            ~ScopedStreamSlice() noexcept { ref = orig; }
        };
        float * const streams_base = (in_vram_streams && sp.vram_streams) ? sp.vram_streams : streams_buf;
        std::vector<std::pair<int, int>> subs;

        if (wpos_all == 0) reset_recurrent_state();

        const size_t gdp_conv_elems = !gdp_states.empty()
                                          ? size_t(cfg.gdp_conv_channels()) * size_t(cfg.gdp_conv_k - 1)
                                          : 0u;
        const size_t gdp_s_elems = !gdp_states.empty()
                                       ? size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk) * size_t(cfg.gdp_dv)
                                       : 0u;
        auto save_gdp_layer_snap = [&](PrefixSnap & snap, int gdp_idx) {
            if (gdp_idx < 0 || size_t(gdp_idx) >= gdp_states.size()) return;
            const auto & gs = gdp_states[size_t(gdp_idx)];
            float * dst = snap.gdp_ptr() + size_t(gdp_idx) * (gdp_conv_elems + gdp_s_elems);
            nemochonk_check(cudaMemcpyAsync(dst, gs.conv, gdp_conv_elems * sizeof(float),
                                            cudaMemcpyDeviceToHost, s()),
                            "saving mid-SW GDP conv snapshot");
            nemochonk_check(cudaMemcpyAsync(dst + gdp_conv_elems, gs.s, gdp_s_elems * sizeof(float),
                                            cudaMemcpyDeviceToHost, s()),
                            "saving mid-SW GDP state snapshot");
        };

        uint64_t slice_seq = 0;

        auto apply_pending_moe = [&](const NemoChonkLayer & pm, int woff, int nw, float * dst_streams = nullptr) {
            float * target_streams = dst_streams ? dst_streams : streams_buf;
            const bool lu_h = mat_wants_half(pm.latent_up, nw);
            common::rmsnorm(sp.whole_lat_acc + size_t(woff) * size_t(L), pm.routed_norm, routed_norm_buf,
                            lu_h ? input_half : nullptr, L, cfg.rms_eps, s(), nw);
            project(pm.latent_up, routed_norm_buf, lu_h ? input_half : nullptr, routed_out_buf, nw);
            nemochonk_cuda::hc_write_inplace(target_streams, routed_out_buf,
                                             cfg.n_expert_shared > 0 ? sp.d_eye3 : pm.hc_ffn_mix,
                                             pm.hc_ffn_write, H, nw, s());
        };

        float * const async_dev_s[2] = {streams_base, sp.streams_alt};

        // Router-guided Pass-A NVMe overlap state: once sub-chunk 0's router IDs land in sp.pinned_ids,
        // reads ONLY confirmed-active cold experts of the current MoE layer into free HostTier blocks
        // and both sw_cache.nvme[0..1] pre-wave buffers in parallel with Pass A (mixer + shared FFN).
        const bool sw_nvme_eligible = sw_host_tier_offload();
        const bool can_pass_a_nvme = sp.nvme_stage_ready && sw_nvme_eligible &&
                                     host_tier_enabled_in_bank && host_tier && bank &&
                                     (bank->transient_scratch_slots() >= 2);
        SuperReadIntoGuard pass_a_guard{bank.get(), {}};
        int pass_a_target_mi = -1;
        int pa_active_slot = -1;  // -1: cold-fill into HostTier; 0 or 1: pre-wave into sw_cache.nvme[slot]
        std::array<std::vector<int>, 2> pa_pre_ids;
        std::array<std::vector<const char *>, 2> pa_pre_ptrs;
        std::array<std::vector<uint8_t>, 2> pa_pre_rm;
        std::array<bool, 2> pa_pre_done{false, false};

        auto start_pass_a_job = [&](int mi, std::vector<int> ids, int slot) {
            if (ids.empty()) return;
            sort_cold_by_disk_order(mi, ids, /*fallback_id_sort=*/true);
            if (prof_sw) sw_pass_a_nvme_exps += uint64_t(ids.size());
            if (slot < 0) {
                bank->begin_host_tier_read_into(mi, ids, nullptr, 0, /*admit_free=*/true, pass_a_guard.job);
            } else {
                sw_cache.nvme[size_t(slot)].copied.wait("nemochonk: NVMe staging upload");
                bank->begin_host_tier_read_into(mi, ids, sw_cache.nvme[size_t(slot)].host.data(),
                                                sp.nvme_slot_stride, /*admit_free=*/false, pass_a_guard.job);
                pa_pre_ids[size_t(slot)] = std::move(ids);
            }
            pass_a_target_mi = mi;
            pa_active_slot = slot;
        };

        auto finish_pass_a_job = [&](bool record_wait, bool preserve_pre_slot = false) {
            if (!pass_a_guard.job.active) return;
            const auto t_w0 = (prof_sw && record_wait) ? SwClock::now() : SwClock::time_point{};
            bank->finish_host_tier_read_into(pass_a_guard.job);
            if (prof_sw && record_wait) sw_pass_a_wait_ms += sw_ms(t_w0, SwClock::now());
            if (!pass_a_guard.job.ext_blocks.empty() && pass_a_target_mi >= 0) {
                bank->unpin_host_tier_ext(pass_a_target_mi, pass_a_guard.job.ext_blocks);
                pass_a_guard.job.ext_blocks.clear();
            }
            if (preserve_pre_slot && (pa_active_slot == 0 || pa_active_slot == 1)) {
                pa_pre_ptrs[size_t(pa_active_slot)] = std::move(pass_a_guard.job.ptrs);
                pa_pre_rm[size_t(pa_active_slot)] = std::move(pass_a_guard.job.ptr_row_major);
                pa_pre_done[size_t(pa_active_slot)] = true;
            }
            pass_a_target_mi = -1;
            pa_active_slot = -1;
        };

        auto clear_pass_a_pre_slots = [&]() {
            for (int sl = 0; sl < 2; ++sl) {
                pa_pre_ids[size_t(sl)].clear();
                pa_pre_ptrs[size_t(sl)].clear();
                pa_pre_rm[size_t(sl)].clear();
                pa_pre_done[size_t(sl)] = false;
            }
        };

        int bg_cold_mi = -1, bg_cold_e = 0;
        std::vector<uint8_t> bg_cold_exhausted(size_t(std::max(1, n_local_moe)), 0u);
        auto pick_cold_target_mi = [&](int start_blk) -> int {
            auto can_fill = [&](int mi2) {
                return mi2 >= 0 && size_t(mi2) < bg_cold_exhausted.size() && !bg_cold_exhausted[size_t(mi2)] &&
                       host_tier->has_layer(mi2) &&
                       host_tier->layer_resident(mi2) < host_tier->layer_blocks_share(mi2) &&
                       host_tier->safe_free_blocks(mi2) > 0;
            };
            for (int blk2 = start_blk; blk2 < hi; ++blk2) {
                const auto & lw2 = local[size_t(blk2 - lo)];
                if (lw2.has_moe && !lw2.float_experts[0].p && can_fill(lw2.moe_idx)) return lw2.moe_idx;
            }
            if (mtp.loaded && mtp.layer.has_moe && !mtp.layer.float_experts[0].p && can_fill(mtp.layer.moe_idx))
                return mtp.layer.moe_idx;
            return -1;
        };
        auto launch_bg_cold_fill = [&](int start_blk, int wave_cap) {
            if (!can_pass_a_nvme || W_all < 4096 || !host_tier || !bank) return;
            if (pass_a_guard.job.active) return;
            while (true) {
                if (bg_cold_mi < 0 ||
                    host_tier->layer_resident(bg_cold_mi) >= host_tier->layer_blocks_share(bg_cold_mi) ||
                    host_tier->safe_free_blocks(bg_cold_mi) <= 0 || bg_cold_e >= E) {
                    bg_cold_mi = pick_cold_target_mi(start_blk);
                    bg_cold_e = 0;
                    if (bg_cold_mi < 0) return;
                }
                const int need = std::min({wave_cap,
                                           host_tier->layer_blocks_share(bg_cold_mi) - host_tier->layer_resident(bg_cold_mi),
                                           host_tier->safe_free_blocks(bg_cold_mi)});
                if (need <= 0) { bg_cold_mi = -1; continue; }
                const bool b_ready = bank->bank_ready(bg_cold_mi);
                const bool has_ord = size_t(bg_cold_mi) < moe_static_order.size() &&
                                     int(moe_static_order[size_t(bg_cold_mi)].size()) == E;
                std::vector<int> fill_ids;
                fill_ids.reserve(size_t(need));
                for (; bg_cold_e < E && int(fill_ids.size()) < need; ++bg_cold_e) {
                    const int e = has_ord ? moe_static_order[size_t(bg_cold_mi)][size_t(bg_cold_e)] : bg_cold_e;
                    if (b_ready && bank->resident(bg_cold_mi, e)) continue;
                    if (host_tier->peek(bg_cold_mi, e) >= 0) continue;
                    fill_ids.push_back(e);
                }
                if (fill_ids.empty()) {
                    if (size_t(bg_cold_mi) < bg_cold_exhausted.size()) bg_cold_exhausted[size_t(bg_cold_mi)] = 1u;
                    bg_cold_mi = -1;
                    continue;
                }
                start_pass_a_job(bg_cold_mi, std::move(fill_ids), -1);
                return;
            }
        };

        RoutedWork work;
        uint32_t next = 0;
        const bool snap_mtp_ok = mtp_enabled && spec_draft_limit > 0 && (!mtp.loaded || ingest_mtp);
        for (size_t pass_i = 0, p_off = 0; pass_i < passes.size(); p_off += size_t(passes[pass_i]), ++pass_i) {
        const uint32_t * const ids = ids_all + p_off;
        const int wpos = wpos_all + int(p_off);
        const int W = passes[pass_i];
        const bool p_last = (pass_i + 1u == passes.size());
        const bool do_sample = do_sample_all && p_last;
        const int sys_rel = (has_mid_sys && sys_target > size_t(wpos) && sys_target <= size_t(wpos + W))
                                ? int(sys_target - size_t(wpos))
                                : 0;
        const int anchor_rel = (has_mid_anchor && anchor_target > size_t(wpos) && anchor_target <= size_t(wpos + W))
                                   ? int(anchor_target - size_t(wpos))
                                   : 0;
        std::vector<int> cuts;
        if (sys_rel > 0 && sys_rel < W) cuts.push_back(sys_rel);
        if (anchor_rel > 0 && anchor_rel < W && anchor_rel != sys_rel) cuts.push_back(anchor_rel);
        std::sort(cuts.begin(), cuts.end());
        cuts.push_back(W);
        subs.clear();
        int cur_off = 0;
        for (int cut : cuts) {
            while (cur_off < cut) {
                const int nw = std::min(chunk, cut - cur_off);
                subs.emplace_back(cur_off, nw);
                cur_off += nw;
            }
        }
        const int M = int(subs.size());
        const NemoChonkLayer * pending_moe = nullptr;
        for (int blk = lo; blk < hi; ++blk) {
            if (!tp && prefill_cancelled()) {
                if (pass_a_guard.job.active) bank->abort_host_tier_read_into(pass_a_guard.job);
                if (!drain_streams()) {
                    fail();
                    throw std::runtime_error("nemochonk: CUDA stream drain failed during prefill cancellation");
                }
                valid = false;
                throw PrefillCancelled();
            }
            if (blk > lo && !in_vram_streams) sp.flush_h_out();
            // Let pure HostTier cold-fill jobs keep streaming across layer boundaries until the next deterministic
            // Pass-A milestone or Pass-B entry reaps them (never poll read_into_done() on wall-clock timing).
            if (pass_a_guard.job.active && pa_active_slot >= 0) finish_pass_a_job(/*record_wait=*/false);
            clear_pass_a_pre_slots();
            const auto & w = local[size_t(blk - lo)];
            const bool is_banked_moe = w.has_moe && w.float_experts[0].p == nullptr && bank != nullptr;
            const bool skip_final_moe = is_banked_moe && (blk + 1 == hi) && (hi == cfg.n_layer) &&
                                        !do_sample && !(mtp.loaded && ingest_mtp) &&
                                        !moe_dump->wants(blk);
            const bool sp_layer_a8_ready =
                is_banked_moe && !skip_final_moe && sp.whole_a8.q != nullptr && sw_layer_a8_format(w.moe_idx) == sw_a8_wf;
            // Snapshot CPU-lane eligibility before Pass A so Pass B never reads unstaged sp.h_lat_h if plan_slots shrinks.
            const bool sp_layer_cpu_ready = is_banked_moe && !skip_final_moe && sw_cpu_ready && cpu_lane_active(w.moe_idx);
            const bool need_full_h_d2h = !in_vram_streams &&
                                         ((blk + 1 < hi) || (hi < cfg.n_layer) || (mtp.loaded && ingest_mtp));

            const bool layer_pa_nvme = is_banked_moe && !skip_final_moe && M >= 2 && can_pass_a_nvme &&
                                       w.moe_idx >= 0 && size_t(w.moe_idx) < moe_slot_bytes.size() &&
                                       moe_slot_bytes[size_t(w.moe_idx)] > 0 &&
                                       moe_slot_bytes[size_t(w.moe_idx)] <= sp.nvme_slot_stride;
            std::vector<uint32_t> pa_routed_cnt;
            if (layer_pa_nvme) pa_routed_cnt.assign(size_t(E), 0u);

            // Deterministic router-guided Pass-A NVMe pre-reading: counts ONLY sub-chunk 0 (`subs[0]`) once
            // `sub0_done` lands, then launches fixed deterministic waves (cold-fill into free HostTier blocks
            // and/or pre-waves into sw_cache.nvme[0..1]) without polling `done()` or `read_into_done()`.
            auto run_pass_a_wave = [&](int cold_cap) {
                if (!layer_pa_nvme) return;
                const int mi = w.moe_idx;
                const bool b_ready = bank->bank_ready(mi);
                if (!b_ready && M < 4) return;
                int target_slot = -1;
                for (int sl = 0; sl < 2; ++sl) {
                    if (pa_pre_ids[size_t(sl)].empty()) { target_slot = sl; break; }
                }
                auto has_pa_cand = [&]() {
                    for (int e = 0; e < E; ++e) {
                        if (pa_routed_cnt[size_t(e)] == 0u) continue;
                        if (b_ready && bank->resident(mi, e)) continue;
                        if (host_tier->peek(mi, e) >= 0) continue;
                        return true;
                    }
                    return false;
                };
                if ((cold_cap <= 0 && target_slot < 0) || !has_pa_cand()) return;
                if (pass_a_guard.job.active) {
                    finish_pass_a_job(/*record_wait=*/true, /*preserve_pre_slot=*/true);
                }
                auto pick_pa_top = [&](int need) {
                    std::vector<std::pair<uint32_t, int>> cands;
                    cands.reserve(size_t(E));
                    for (int e = 0; e < E; ++e) {
                        const uint32_t cnt = pa_routed_cnt[size_t(e)];
                        if (cnt == 0u) continue;
                        if (b_ready && bank->resident(mi, e)) continue;
                        if (host_tier->peek(mi, e) >= 0) continue;
                        cands.push_back({cnt, e});
                    }
                    auto out = take_top_scored(cands, size_t(std::max(0, need)));
                    for (int e : out) pa_routed_cnt[size_t(e)] = 0u;
                    return out;
                };
                if (cold_cap > 0) {
                    const int need = std::min({cold_cap,
                                               host_tier->layer_blocks_share(mi) - host_tier->layer_resident(mi),
                                               host_tier->safe_free_blocks(mi)});
                    if (need > 0) {
                        if (auto fill_ids = pick_pa_top(need); !fill_ids.empty()) {
                            start_pass_a_job(mi, std::move(fill_ids), -1);
                            return;
                        }
                    }
                }
                if (target_slot < 0) return;
                if (auto pre_ids = pick_pa_top(sp.nvme_wave_cap); !pre_ids.empty()) {
                    start_pass_a_job(mi, std::move(pre_ids), target_slot);
                }
            };
            const int pa_wave0_wi = std::min(2, M - 1);
            const int pa_wave1_wi = M / 2;
            const int pa_wave2_wi = (3 * M) / 4;
            const bool pa_in_loop_tail = !in_vram_streams && !sp.h_host_reg;

            // On non-MoE dense/DSA layers during large cold prefills (W_all >= 4096), launch one deterministic
            // cold-fill wave per layer to pre-fill upcoming cold MoE layers' free HostTier blocks.
            const bool dense_cold_fill_on = (!is_banked_moe && W_all >= 4096 && M >= 4 && can_pass_a_nvme &&
                                             host_tier != nullptr && bank != nullptr);
            bool dense_cold_deferred = false;

            const auto t_pa0 = prof_sw ? SwClock::now() : SwClock::time_point{};
            const bool upfront_recv = (blk == lo && lo > 0 && !p_last);
            const bool upfront_vram_recv = upfront_recv && in_vram_streams;
            const bool upfront_host_recv = upfront_recv && !in_vram_streams && M >= 2 && sp.h_host != nullptr;
            const bool load_from_host = (blk > lo) || upfront_host_recv;
            if (upfront_vram_recv) {
                // Drain all M incoming peer sub-chunks into resident VRAM upfront on non-final passes so upstream
                // Finalize finishes after peer copies (~10-20 ms) instead of blocking behind blk==lo Pass-A compute.
                ScopedStreamSlice recv_slice(streams_buf, streams_buf);
                for (int rwi = 0; rwi < M; ++rwi) {
                    streams_buf = streams_base + size_t(subs[size_t(rwi)].first) * h_stride;
                    relay_streams(/*send=*/false, subs[size_t(rwi)].second);
                    if (rwi == 0) synchronize_blocking("waiting for super-window peer relay");
                }
            } else if (upfront_host_recv) {
                // Drain all M incoming peer sub-chunks into sp.h_host upfront on non-final passes so upstream
                // Finalize avoids waiting for blk==lo Pass-A compute under Host-TCP backpressure.
                for (int rwi = 0; rwi < M; ++rwi) {
                    const int rw_off = subs[size_t(rwi)].first;
                    const int rw_n = subs[size_t(rwi)].second;
                    const size_t rslot = size_t(rwi & 1);
                    ScopedStreamSlice recv_slice(streams_buf, async_stream_io ? async_dev_s[rslot] : streams_base);
                    if (async_stream_io) sp.d2h_fence(rslot).before(s(), "nemochonk: upfront peer recv D2H");
                    relay_streams(/*send=*/false, rw_n);
                    if (rwi == 0) synchronize_blocking("waiting for super-window peer relay");
                    if (async_stream_io) {
                        sp.dev_comp[rslot].record(s(), "nemochonk: upfront peer recv ready");
                        sp.save_async_h_sub(async_dev_s[rslot], rslot, rw_off, rw_n);
                    } else {
                        sp.save_h_sub(streams_buf, rw_off, rw_n, rwi, 0);
                    }
                }
                sp.flush_h_out();
            }
            if (async_stream_io && load_from_host && M > 0) {
                sp.stage_h2d(async_dev_s, subs, 0, need_full_h_d2h);
            }
            // ---------------- Pass A: sub-chunked Mixer + Shortcut Router + Shared Expert ----------------
            {
            nemochonk_detail::LayerDqScope ldq_scope(active_layer_dq, &sp.layer_dq, bank.get(), M >= 2);
            int last_i8_wi = -1;
            for (int i = 0; i < M; ++i) if (subs[size_t(i)].second >= 64) last_i8_wi = i;
            for (int wi = 0; wi < M; ++wi) {
                if (active_layer_dq) {
                    active_layer_dq->read_only = (wi + 1 == M);
                    active_layer_dq->skip_i8_as_f16 = (wi < last_i8_wi);
                }
                if (layer_pa_nvme) {
                    if (wi == pa_wave0_wi) {
                        sw_cache.sub0_done.wait("nemochonk: super-window routed IDs");
                        const int end_a = subs[0].second * K;
                        for (int a = 0; a < end_a; ++a) {
                            const int e = sp.pinned_ids[a];
                            if (e >= 0 && e < E) ++pa_routed_cnt[size_t(e)];
                        }
                        const int w0_cold = (M >= 4) ? (M >= 6 ? std::max(sp.nvme_wave_cap, 48) : sp.nvme_wave_cap) : 0;
                        run_pass_a_wave(w0_cold);
                    } else if (pa_in_loop_tail &&
                               ((!bank->bank_ready(w.moe_idx) && M >= 8 && wi == pa_wave1_wi) ||
                                (bank->bank_ready(w.moe_idx) && M >= 16 && wi == pa_wave2_wi))) {
                        const int w_cold = !bank->bank_ready(w.moe_idx) ? sp.nvme_wave_cap : 0;
                        run_pass_a_wave(w_cold);
                    }
                }
                const int woff = subs[size_t(wi)].first;
                const int nw = subs[size_t(wi)].second;
                const int sub_pos = wpos + woff;
                const size_t cur_slot = size_t(wi & 1);
                ScopedStreamSlice stream_slice(
                    streams_buf,
                    async_stream_io
                        ? async_dev_s[cur_slot]
                        : (in_vram_streams ? (streams_base + size_t(woff) * h_stride) : streams_base));

                if (!load_from_host) {
                    if (async_stream_io) sp.d2h_fence(cur_slot).before(s(), "nemochonk: Pass-A stream save");
                    if (lo == 0) {
                        if (wi > 0) {
                            sw_cache.embed.wait("nemochonk: super-window embedding upload");
                        }
                        embedding.gather_f32(ids + woff, size_t(nw), pinned_embed);
                        if (!active_images.empty()) {
                            overlay_prompt_images(active_images, sub_pos, nw, pinned_embed);
                        }
                        nemochonk_check(cudaMemcpyAsync(x_buf, pinned_embed, size_t(nw) * size_t(H) * sizeof(float),
                                                        cudaMemcpyHostToDevice, s()),
                                        "uploading super-window token embeddings");
                        sw_cache.embed.record(s(), "nemochonk: super-window embedding upload");
                        nemochonk_cuda::hc_init_streams(x_buf, streams_buf, S, H, nw, s());
                    } else if (!upfront_vram_recv) {
                        relay_streams(/*send=*/false, nw);
                        if (wi == 0) synchronize_blocking("waiting for super-window peer relay");
                    }
                } else {
                    if (async_stream_io) {
                        sp.h2d_fence(cur_slot).before(s(), "nemochonk: Pass-A stream upload");
                        if (wi + 1 < M) sp.stage_h2d(async_dev_s, subs, wi + 1, need_full_h_d2h);
                    } else if (!in_vram_streams) {
                        sp.upload_h_sub(streams_buf, woff, nw, wi);
                    }
                    if (pending_moe) apply_pending_moe(*pending_moe, woff, nw);
                }

                if (dense_cold_fill_on && wi == 0) {
                    if (!pass_a_guard.job.active) {
                        const int wave_cap = w.has_dense_ffn ? std::max(sp.nvme_wave_cap, 48) : sp.nvme_wave_cap;
                        launch_bg_cold_fill(blk + 1, wave_cap);
                    } else {
                        dense_cold_deferred = true;
                    }
                }

                if (!w.has_moe) {
                    run_mixer(w, sub_pos, nw, /*save_verify=*/false);
                    if (w.has_dense_ffn) {
                        const bool ffn_h = mat_wants_half(w.ffn_up, nw);
                        nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_ffn_read, w.ffn_norm, x_buf,
                                                        ffn_h ? input_half : nullptr, H, cfg.rms_eps, nw, s());
                        run_2mat_ffn(w.ffn_up, w.ffn_down, y_buf, nw, ffn_h ? input_half : nullptr);
                        nemochonk_cuda::hc_write_inplace(streams_buf, y_buf, w.hc_ffn_mix, w.hc_ffn_write, H, nw, s());
                    }
                } else if (!is_banked_moe) {
                    run_block_moe(w, sub_pos, nw, /*is_prefill=*/true, /*save_verify=*/false);
                } else if (skip_final_moe) {
                    run_mixer(w, sub_pos, nw, /*save_verify=*/false);
                } else {
                    // Pre-mixer Shortcut-MoE readout + router + latent_down across sub-chunk
                    const bool sc_h = w.moe_pre_fused.p
                                          ? mat_wants_half(w.moe_pre_fused, nw)
                                          : (mat_wants_half(w.router, nw) || mat_wants_half(w.latent_down, nw));
                    nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_moe_read, w.ffn_pre_exp_norm, shortcut_buf,
                                                    sc_h ? input_half : nullptr, H, cfg.rms_eps, nw, s());
                    const float * rl_p = nullptr;
                    const float * lat_p = nullptr;
                    project_moe_pre(w, shortcut_buf, sc_h ? input_half : nullptr, nw, rl_p, lat_p, /*allow_bf16_reuse=*/true);
                    const bool use_async_mpre = sp.async_mpre_d2h;
                    if (use_async_mpre && wi >= 2) {
                        sp.mpre_d2h[cur_slot].before(s(), "nemochonk: prior MoE pre D2H");
                    }
                    int * const ids_dst = use_async_mpre ? sp.d_ids_stage[cur_slot] : expert_ids;
                    moe_common::route_sigmoid_topk(rl_p, w.router_bias, ids_dst,
                                                   sp.whole_weights + size_t(woff) * size_t(K), E, K,
                                                   cfg.expert_weights_norm, cfg.routed_scale,
                                                   cfg.router_bias_on_logits, nw, s());
                    if (moe_dump->on()) capture_moe_inputs(w, lat_p, ids_dst, sp.whole_weights + size_t(woff) * size_t(K), nw);
                    __half * lat_h_dst = nullptr;
                    if (!sp_layer_a8_ready || sp_layer_cpu_ready) {
                        __half * const lat_stage = sp.d_lat_h_stage[use_async_mpre ? cur_slot : 0u];
                        lat_h_dst = (sp_layer_a8_ready && lat_stage)
                                        ? lat_stage
                                        : (sp.whole_lat_h ? (sp.whole_lat_h + size_t(woff) * size_t(L)) : nullptr);
                        if (!lat_h_dst) {
                            throw std::logic_error("nemochonk: missing super-window latent staging buffer");
                        }
                        common::f32_to_half(lat_p, lat_h_dst, nw * L, s());
                    }
                    // Signal d2h_s before act_a8 so routed IDs + CPU latent D2H overlap with A8 quantization on s().
                    const cudaStream_t mpre_s = use_async_mpre ? d2h_s : s();
                    if (use_async_mpre) {
                        sp.mpre_ready[cur_slot].record(s(), "nemochonk: MoE pre ready");
                        sp.mpre_ready[cur_slot].before(d2h_s, "nemochonk: MoE pre ready");
                    }
                    nemochonk_check(cudaMemcpyAsync(sp.pinned_ids + size_t(woff) * size_t(K), ids_dst,
                                                    size_t(nw) * size_t(K) * sizeof(int),
                                                    cudaMemcpyDeviceToHost, mpre_s),
                                    "reading super-window routed IDs");
                    if (wi == 0 && layer_pa_nvme) {
                        sw_cache.sub0_done.record(mpre_s, "nemochonk: super-window routed IDs");
                    }
                    if (sp_layer_cpu_ready) {
                        nemochonk_check(cudaMemcpyAsync(sp.h_lat_h + size_t(woff) * size_t(L), lat_h_dst,
                                                        size_t(nw) * size_t(L) * sizeof(__half),
                                                        cudaMemcpyDeviceToHost, mpre_s),
                                        "reading super-window latent inputs for CPU lane");
                    }
                    if (use_async_mpre && wi + 2 < M) {
                        sp.mpre_d2h[cur_slot].record(d2h_s, "nemochonk: MoE pre D2H");
                    }
                    if (wi + 1 == M) {
                        nemochonk_check(cudaEventRecord(route_ev.get(), mpre_s), "recording super-window route event");
                    }
                    if (sp_layer_a8_ready) {
                        // Quantize FP32 lat_p directly (matches run_block_moe chunked prefill; avoids FP16 double-rounding).
                        const Mat & in_desc = moe_a8_in_desc[size_t(w.moe_idx)];
                        const A8Act sub_a8 = in_desc.fmt->a8_act_slice(sp.whole_a8, L, woff);
                        in_desc.fmt->act_a8(in_desc, lat_p, nw, L, sub_a8, s());
                    }

                    run_mixer(w, sub_pos, nw, /*save_verify=*/false);
                    if (cfg.n_expert_shared > 0) {
                        const bool sh_h = mat_wants_half(w.shared_up, nw);
                        nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_ffn_read, w.ffn_norm, x_buf,
                                                        sh_h ? input_half : nullptr, H, cfg.rms_eps, nw, s());
                        run_2mat_ffn(w.shared_up, w.shared_down, shared_buf, nw, sh_h ? input_half : nullptr);
                        nemochonk_cuda::hc_write_inplace(streams_buf, shared_buf, w.hc_ffn_mix, w.hc_ffn_write,
                                                         H, nw, s());
                    }
                }

                if (wi + 1 == M) ldq_scope.end();

                if (w.is_gdp) {
                    if (sys_rel > 0 && woff + nw == sys_rel) save_gdp_layer_snap(pc_sys, w.gdp_idx);
                    if (anchor_rel > 0 && woff + nw == anchor_rel) save_gdp_layer_snap(pc_anchor, w.gdp_idx);
                }

                if (async_stream_io) {
                    sp.dev_comp[cur_slot].record(s(), "nemochonk: Pass-A compute");
                    if (need_full_h_d2h) {
                        sp.save_async_h_sub(async_dev_s[cur_slot], cur_slot, woff, nw);
                    } else if (do_sample && wi + 1 == M) {
                        sp.save_h_sub(streams_buf, W - 1, 1, 0, nw - 1);
                    }
                } else if (need_full_h_d2h) {
                    sp.save_h_sub(streams_buf, woff, nw, wi, 0);
                } else if (!in_vram_streams && do_sample && wi + 1 == M) {
                    sp.save_h_sub(streams_buf, W - 1, 1, 0, nw - 1);
                }
            }
            ldq_scope.end();
            }

            if (dense_cold_deferred) {
                if (pass_a_guard.job.active && pa_active_slot < 0) finish_pass_a_job(/*record_wait=*/true);
                const int wave_cap = w.has_dense_ffn ? std::max(sp.nvme_wave_cap, 48) : sp.nvme_wave_cap;
                launch_bg_cold_fill(blk + 1, wave_cap);
            }
            if (is_banked_moe && !skip_final_moe) {
                if (layer_pa_nvme) {
                    // On warm banks, only chain pre-wave 1 when M >= 16 (Pass A long enough to hide pre-wave 0);
                    // shorter passes enter Pass B immediately so run_res_lot + CPU/RAM waves overlap pre-wave 0.
                    // Launch at most one wave at Pass-A exit (matches pa_in_loop_tail wave count with zero back-to-back stall).
                    const bool cold_bank = !bank->bank_ready(w.moe_idx);
                    if (cold_bank && M >= 6 && (!pa_in_loop_tail || M < 8)) {
                        run_pass_a_wave(sp.nvme_wave_cap);
                    } else if (!cold_bank && !pa_in_loop_tail && M >= 16) {
                        run_pass_a_wave(0);
                    }
                }
                nemochonk_check(cudaEventSynchronize(route_ev.get()), "nemochonk: super-window routed IDs");
            }
            if (prof_sw) {
                sw_pass_a_ms += sw_ms(t_pa0, SwClock::now());
            }
            if (!is_banked_moe || skip_final_moe) {
                pending_moe = nullptr;
            } else {
                // ---------------- Pass B: Expert-Major Routed MoE across ALL W tokens ----------------
                const int mi = w.moe_idx;
                const int F = moe_ff_of(mi);
                bank->det_tick();
                nemochonk_check(cudaMemsetAsync(sp.whole_lat_acc, 0, size_t(W) * size_t(L) * sizeof(float), s()),
                                "clearing super-window latent accumulator");
                if (shared_dq_scratch && copy_s != s()) {
                    sw_cache.pass_a_done.record(s(), "nemochonk: Pass-A done");
                    sw_cache.pass_a_done.before(copy_s, "nemochonk: Pass-A done");
                }
                if (pass_a_guard.job.active && pa_active_slot < 0) {
                    finish_pass_a_job(/*record_wait=*/true);
                }

                work.build(sp.pinned_ids, size_t(W) * size_t(K), E, route_tail_start(W, K), "nemochonk: super-window");
                const auto & buckets = work.of;

                    auto run_loaded_lot = [&](const Mat & u, const Mat & d,
                                              const std::vector<int> & lot_ids, const std::vector<int> & phys_slots,
                                              int slots_bank, const std::function<void()> & wait_before_first) {
                        if (lot_ids.empty() || slots_bank <= 0) return;
                    if (!u.fmt || !d.fmt)
                        throw std::runtime_error("nemochonk: super-window routed experts missing WeightFormat");
                    const int max_cap = std::max(1, int(sp.max_group_ints / size_t(slots_bank)));
                    const bool mmq_buf_ok = sp.mq_act && sp.d_tiles &&
                                            tqllm_cuda::mmq_device_tiles_bound(sp.batch_cap, slots_bank, 8) <= sp.tiles_cap;
                    auto can_mmq = [&](const Mat & m, int cols) {
                        return mmq_buf_ok && tqllm_cuda::mmq_supports(m.fmt->expert_kernel_id(), cols) &&
                               tqllm_cuda::mmq_act_bytes(sp.batch_cap, cols) <= sp.mq_act_bytes;
                    };
                    const bool u_mmq = can_mmq(u, L);
                    const bool d_mmq = can_mmq(d, F);
                    const bool u_shared_a8 = (sp_layer_a8_ready && u.fmt == sw_a8_wf);
                    if (!u_shared_a8 && (!sp.whole_lat_h || !sp.d_batch_xh)) {
                        throw std::logic_error("nemochonk: missing super-window FP16 latent buffers");
                    }

                    bool first_slice = true;
                    auto exec_slice = [&](const GatheredSlice & slice) {
                        const int a_batch = slice.rows, cap = slice.cap;
                        const int buf = int(slice_seq++ & 3u);
                        auto & meta = sw_cache.meta[size_t(buf)];
                        meta.copied.wait("nemochonk: super-window metadata");
                        const GatheredLists h(meta.host.data(), slots_bank, slice, buckets, K);

                        // Upload tiny slice metadata on `s()` so `bank_miss_stream` stays dedicated to overlapping
                        // next-wave weight H2D DMAs without serializing `res_uniq` or ping-pong scratch waves.
                        nemochonk_check(cudaMemcpyAsync(sp.d_counts[size_t(buf)], h.counts,
                                                        size_t(slots_bank) * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()),
                                        "uploading super-window expert counts");
                        nemochonk_check(cudaMemcpyAsync(sp.d_groups[size_t(buf)], h.groups,
                                                        size_t(slots_bank) * size_t(cap) * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()),
                                        "uploading super-window expert groups");
                        nemochonk_check(cudaMemcpyAsync(sp.d_gather_tok[size_t(buf)], h.token,
                                                        size_t(a_batch) * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()),
                                        "uploading super-window gather map");
                        int * h_sorted = sp.sorted_scatter_map(buf);
                        nemochonk_fill_sorted_scatter_map(h.assignment, a_batch, sp.batch_cap, h_sorted);
                        nemochonk_check(cudaMemcpyAsync(sp.d_scatter_asg[size_t(buf)], h_sorted,
                                                        size_t(a_batch) * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()),
                                        "uploading super-window scatter map");
                        if (first_slice) {
                            if (wait_before_first) wait_before_first();
                            first_slice = false;
                        }
                        if (!u_shared_a8) {
                            nemochonk_cuda::gather_rows_half(sp.whole_lat_h, sp.d_gather_tok[size_t(buf)],
                                                             sp.d_batch_xh, a_batch, L, s());
                        }
                        const A8ExpertRoutes r_sw_base{nullptr, sp.d_counts[size_t(buf)], sp.d_groups[size_t(buf)],
                                                       a_batch, 1, slots_bank, cap, nullptr, 0, h.counts};
                        auto run_proj = [&](const Mat & m, int rows, int cols, const __half * xin,
                                            __nv_bfloat16 * yout, bool use_mmq, const char * tag,
                                            A8Act shared_act = {}, const int * row_map = nullptr) {
                            bool ok = false;
                            if (m.fmt->has_expert_a8()) {
                                A8ExpertRoutes r_sw = r_sw_base;
                                r_sw.shared_row_map = row_map;
                                const size_t ex_b = m.fmt->expert_a8_extra_bytes(rows, cols, r_sw, false);
                                void * ex_ws = a8_ws_or_null(a8_exp_extra_ws, a8_exp_extra_ws_bytes, ex_b, s());
                                if (shared_act.q) {
                                    m.fmt->expert_gateup_a8(m, {}, rows, nullptr, r_sw, {yout}, {}, /*bf16=*/true, s(),
                                                            nullptr, shared_act, ex_ws);
                                } else {
                                    const size_t act_b = m.fmt->a8_act_bytes(cols, a_batch);
                                    m.fmt->expert_down_a8(m, rows, xin, r_sw, {yout}, /*bf16=*/true, s(),
                                                          a8_ws_or_null(a8_exp_act_ws, a8_exp_act_ws_bytes, act_b, s()), ex_ws);
                                }
                                ok = true;
                            } else if (use_mmq) {
                                const int fid = m.fmt->expert_kernel_id();
                                tqllm_cuda::mmq_quantize_act(xin, a_batch, cols, sp.mq_act, s(),
                                                             tqllm_cuda::mmq_act_layout(fid));
                                ok = tqllm_cuda::mmq_expert_gemm(fid, static_cast<const uint8_t *>(m.p), m.aux,
                                                                 /*tiled=*/false, rows, cols,
                                                                 sp.d_counts[size_t(buf)], h.counts,
                                                                 sp.d_groups[size_t(buf)], cap, slots_bank, /*div=*/1,
                                                                 sp.mq_act, a_batch, yout, sp.d_tiles, sp.tiles_cap, s());
                            } else {
                                ok = m.fmt->expert_gemm_with_host_counts(m, xin, yout, rows,
                                                                         sp.d_counts[size_t(buf)], h.counts,
                                                                         sp.d_groups[size_t(buf)], cap, slots_bank, 1,
                                                                         /*per_slot_input=*/true, s());
                            }
                            if (!ok) {
                                throw std::runtime_error(std::string("nemochonk: super-window ") +
                                                         (use_mmq ? "MMQ " : "") + tag +
                                                         " GEMM refused " + m.fmt->name());
                            }
                        };
                        const bool u_fused = !u.fmt->has_expert_a8() && !u_mmq &&
                            u.fmt->expert_gemm_clamped_relu_sqr_h(
                                u, sp.d_batch_xh, expert_act_h, F, cfg.relu_clamp,
                                sp.d_counts[size_t(buf)], h.counts, sp.d_groups[size_t(buf)],
                                cap, slots_bank, 1, /*per_slot_input=*/true, s());
                        bool dn_fused = false;
                        if (!u_fused) {
                            run_proj(u, F, L, sp.d_batch_xh, expert_up_b, u_mmq, "up",
                                     u_shared_a8 ? sp.whole_a8 : A8Act{},
                                     u_shared_a8 ? sp.d_gather_tok[size_t(buf)] : nullptr);
                            dn_fused = d.fmt->has_expert_a8() &&
                                d.fmt->expert_down_a8_bf16_clamped_relu_sqr(
                                    d, L, expert_up_b, cfg.relu_clamp, r_sw_base, {expert_down_b}, /*bf16=*/true, s(),
                                    a8_ws_or_null(a8_exp_act_ws, a8_exp_act_ws_bytes, d.fmt->a8_act_bytes(F, a_batch), s()),
                                    a8_ws_or_null(a8_exp_extra_ws, a8_exp_extra_ws_bytes,
                                                  d.fmt->expert_a8_extra_bytes(L, F, r_sw_base, false), s()));
                            if (!dn_fused) {
                                nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h,
                                                                              size_t(a_batch) * size_t(F), cfg.relu_clamp, s());
                            }
                        }
                        if (!dn_fused) run_proj(d, L, F, expert_act_h, expert_down_b, d_mmq, "down");
                        // the gather map is consumed by now (same stream): reuse it for the sorted source rows
                        nemochonk_check(cudaMemcpyAsync(sp.d_gather_tok[size_t(buf)], h_sorted + sp.batch_cap,
                                                        size_t(a_batch) * sizeof(int), cudaMemcpyHostToDevice, s()),
                                        "uploading super-window sorted rows");
                        nemochonk_cuda::weighted_sorted_add_bf16_f32(expert_down_b, sp.d_scatter_asg[size_t(buf)],
                                                                     sp.d_gather_tok[size_t(buf)], sp.whole_weights,
                                                                     sp.whole_lat_acc, W, a_batch, L, K, s());
                        meta.copied.record(s(), "nemochonk: super-window metadata");
                    };

                        for (const int slot : phys_slots)
                            if (slot < 0 || slot >= slots_bank) throw std::runtime_error("nemochonk: super-window expert without a bank slot");
                        for_each_slice(lot_ids, phys_slots, buckets, sp.batch_cap, max_cap, exec_slice);
                    };

                std::vector<int> full_slot_of;
                if (try_activate_full_bank(mi) && bank->full_bank(mi, full_slot_of)) {
                    if (pass_a_guard.job.active) finish_pass_a_job(/*record_wait=*/false);
                    std::vector<int> act_ids, act_slots;
                    act_ids.reserve(size_t(E));
                    act_slots.reserve(size_t(E));
                    for (int e = 0; e < E; ++e) {
                        if (!buckets[size_t(e)].empty()) {
                            act_ids.push_back(e);
                            act_slots.push_back(full_slot_of[size_t(e)]);
                        }
                    }
                    run_loaded_lot(bank->bank_mat(mi, 1), bank->bank_mat(mi, 2), act_ids, act_slots, E, nullptr);
                } else {
                    const NemoChonkSlotPlanGuard plan_guard(*bank, mi);
                    const int bank_cap = plan_guard.cap;
                    bool ready = bank->bank_ready(mi);
                    // Credit window routing statistics so ARC-Heat retains the hottest experts in VRAM and
                    // frequency-based HostTier admission admits hot experts on topic shifts.
                    const auto & tail_cnt = work.tail;
                    const auto & total_cnt = work.total;
                    const bool incremental_warm = (cached_tokens > 0) && ready;
                    (void)bank->begin_prefill_window(mi, tail_cnt, total_cnt, bank_cap, false, incremental_warm);

                    std::vector<int> res_uniq, cold_uniq;
                    res_uniq.reserve(size_t(E));
                    cold_uniq.reserve(size_t(E));
                    for (int e = 0; e < E; ++e) {
                        if (buckets[size_t(e)].empty()) continue;
                        if (ready && bank->resident(mi, e)) res_uniq.push_back(e);
                        else cold_uniq.push_back(e);
                    }
                    std::sort(cold_uniq.begin(), cold_uniq.end(), [&](int a, int b) {
                        const size_t sa = buckets[size_t(a)].size(), sb = buckets[size_t(b)].size();
                        return sa != sb ? sa > sb : a < b;
                    });

                    auto pick_hot_cands = [&](const std::vector<int> & pool, size_t max_n,
                                              bool require_hot, bool inc_warm) {
                        std::vector<std::pair<int64_t, int>> cands;
                        cands.reserve(pool.size());
                        for (int e : pool) {
                            if (require_hot) {
                                const bool hot = inc_warm ? (tail_cnt[size_t(e)] >= 2 || total_cnt[size_t(e)] >= 4)
                                                          : (tail_cnt[size_t(e)] > 0 || total_cnt[size_t(e)] >= 4);
                                if (!hot) continue;
                            }
                            const int64_t sc = int64_t(tail_cnt[size_t(e)]) * 4 + int64_t(total_cnt[size_t(e)]);
                            cands.push_back({sc, e});
                        }
                        return take_top_scored(cands, max_n);
                    };

                    auto run_bank_lot = [&](const std::vector<int> & ids_lot, bool protect) {
                        const auto lot_slots = bank->prepare_prefill_lot(mi, ids_lot, 0, protect);
                        run_loaded_lot(bank->up(), bank->down(), ids_lot, lot_slots, bank_cap,
                                       [&]() { bank->wait_misses(); });
                    };

                    // On the very first cold super-window (lazy bank not yet built), bootstrap the VRAM bank
                    // with up to min(bank_cap, 8) hottest tail+total experts so `bank_ready(mi)` flips true
                    // and the remaining ~E-8 cold experts run through the 3-stage NVMe||RAM||PCIe||GPU pipeline.
                    bool bootstrapped_cold = false;
                    int seed_lot_n = 0;
                    std::vector<uint8_t> in_seed(size_t(E), 0u);
                    if (!ready && sp.nvme_stage_ready && sw_nvme_eligible &&
                        host_tier_enabled_in_bank && host_tier && bank->transient_scratch_slots() >= 2 &&
                        !cold_uniq.empty()) {
                        if (pass_a_guard.job.active) finish_pass_a_job(/*record_wait=*/true, /*preserve_pre_slot=*/true);
                        const auto seed_lot = bank->fit_subset(mi, pick_hot_cands(cold_uniq, size_t(std::min(bank_cap, 8)),
                                                                                  /*require_hot=*/false, /*inc_warm=*/false));
                        seed_lot_n = int(seed_lot.size());
                        for (int e : seed_lot) in_seed[size_t(e)] = 1u;
                        erase_masked(cold_uniq, in_seed);
                        run_bank_lot(seed_lot, /*protect=*/false);
                        ready = bank->bank_ready(mi);
                        bootstrapped_cold = ready;
                    }

                    const int scan_slots = ExpertHeatPolicy::scan_slots_for(bank_cap);
                    const bool protect_vram = ready && scan_slots >= 2;
                    const bool protect_scan = protect_vram || host_tier_scan_bypass;
                    const int cold_wave = protect_vram ? std::max(1, std::min(bank_cap, scan_slots))
                                                       : std::max(1, bank_cap);

                    const int scr_slots = (ready && host_tier_enabled_in_bank && host_tier)
                                              ? bank->transient_scratch_slots()
                                              : 0;
                    const int scr_half = scr_slots / 2;
                    const bool use_nvme_pipe = sp.nvme_stage_ready && sw_nvme_eligible &&
                                               scr_half > 0 && sp.nvme_wave_cap >= scr_half &&
                                               size_t(mi) < moe_slot_bytes.size() &&
                                               moe_slot_bytes[size_t(mi)] > 0 &&
                                               moe_slot_bytes[size_t(mi)] <= sp.nvme_slot_stride;

                    // On a freshly-bootstrapped cold layer (only 8/bank_cap slots filled), fill the remaining
                    // empty VRAM bank slots directly from already-RAM-resident hottest experts (0 extra NVMe reads,
                    // 0 extra H2D/compute, and releases those HostTier blocks back for subsequent NVMe admissions),
                    // avoiding immediate cold-bank decode stalls and promotion misses. Ext-pin upfront so
                    // concurrent NVMe waves cannot evict them before prepare_prefill_lot() runs.
                    SuperExtPinGuard warm_pin_guard;
                    std::vector<int> warm_ram_lot;
                    if (bootstrapped_cold && use_nvme_pipe && host_tier && bank_cap > seed_lot_n && !cold_uniq.empty()) {
                        std::vector<int> ram_pool;
                        ram_pool.reserve(cold_uniq.size());
                        for (int e : cold_uniq) {
                            if (host_tier->peek(mi, e) >= 0) ram_pool.push_back(e);
                        }
                        auto cand_warm = pick_hot_cands(ram_pool, size_t(bank_cap - seed_lot_n),
                                                        /*require_hot=*/false, /*inc_warm=*/false);
                        if (!cand_warm.empty()) {
                            std::vector<const char *> warm_ptrs;
                            warm_pin_guard.cache = bank.get();
                            warm_pin_guard.layer = mi;
                            bank->pin_host_tier_ram_hits_ext(mi, cand_warm, warm_ptrs, warm_pin_guard.ext_blocks);
                            warm_ram_lot.reserve(cand_warm.size());
                            std::vector<uint8_t> in_warm(size_t(E), 0u);
                            for (size_t i = 0; i < cand_warm.size(); ++i) {
                                if (i < warm_ptrs.size() && warm_ptrs[i]) {
                                    const int e = cand_warm[i];
                                    warm_ram_lot.push_back(e);
                                    in_warm[size_t(e)] = 1u;
                                    in_seed[size_t(e)] = 1u;
                                }
                            }
                            if (!warm_ram_lot.empty()) erase_masked(cold_uniq, in_warm);
                        }
                    }

                    // When streaming cold NVMe waves through transient scratch (0 VRAM writes), reserve up to
                    // min(8, scan_slots) hottest tail missing experts for one final bank lot on cold prompts so
                    // VRAM banks warm up for immediate decode with zero duplicate reads or compute.
                    std::vector<int> hot_lot;
                    if (use_nvme_pipe && !incremental_warm && !bootstrapped_cold && protect_vram && !cold_uniq.empty()) {
                        hot_lot = pick_hot_cands(cold_uniq, size_t(std::min(8, scan_slots)),
                                                 /*require_hot=*/true, /*inc_warm=*/false);
                        if (!hot_lot.empty()) {
                            std::vector<uint8_t> in_hot(size_t(E), 0u);
                            for (int e : hot_lot) in_hot[size_t(e)] = 1u;
                            erase_masked(cold_uniq, in_hot);
                        }
                    }

                    // Partition cold experts into RAM-resident (8+8 transient GPU scratch + concurrent CPU lane,
                    // 0 VRAM evictions) and NVMe/overflow cold experts.
                    SuperExtPinGuard pin_guard;
                    std::vector<int> scr_cold_ids, lot_cold_ids;
                    std::vector<const char *> scr_cold_ptrs;
                    if (scr_half > 0 && !cold_uniq.empty()) {
                        const int active_blocks = host_tier->class_active_blocks(mi);
                        const int rem_pin = std::max(0, active_blocks - std::max(cold_wave, K) - int(warm_ram_lot.size()));
                        const size_t n_try = std::min(cold_uniq.size(), size_t(rem_pin));
                        if (n_try > 0) {
                            std::vector<int> try_ids(cold_uniq.begin(), cold_uniq.begin() + ptrdiff_t(n_try));
                            std::vector<const char *> try_ptrs;
                            pin_guard.cache = bank.get();
                            pin_guard.layer = mi;
                            bank->pin_host_tier_ram_hits_ext(mi, try_ids, try_ptrs, pin_guard.ext_blocks);
                            scr_cold_ids.reserve(n_try);
                            scr_cold_ptrs.reserve(n_try);
                            lot_cold_ids.reserve(cold_uniq.size());
                            for (size_t i = 0; i < n_try; ++i) {
                                if (i < try_ptrs.size() && try_ptrs[i]) {
                                    scr_cold_ids.push_back(try_ids[i]);
                                    scr_cold_ptrs.push_back(try_ptrs[i]);
                                } else {
                                    lot_cold_ids.push_back(try_ids[i]);
                                }
                            }
                            for (size_t i = n_try; i < cold_uniq.size(); ++i) lot_cold_ids.push_back(cold_uniq[i]);
                        } else {
                            lot_cold_ids = cold_uniq;
                        }
                    } else {
                        lot_cold_ids = cold_uniq;
                    }

                    // Sort NVMe cold experts by physical shard/offset order (falls back to ascending ID for GGUF).
                    sort_cold_by_disk_order(mi, lot_cold_ids, /*fallback_id_sort=*/true);

                    // Concurrent CPU-lane offload for lightest RAM-resident cold experts (runs in parallel with
                    // GPU VRAM hits, PCIe scratch waves, and NVMe reads to reduce RAM-hit GPU staging latency).
                    // Leave 2 physical cores free for ReadPool when NVMe is active and account for shared DDR4
                    // contention so CPU finishes ahead of GPU/NVMe (cpu_wait ~ 0 ms, zero ReadPool starvation).
                    // Declared AFTER `pin_guard` so unwinding waits for CPU threads BEFORE unpinning HostTier blocks.
                    struct SuperCpuWaitGuard {
                        HostTierCpuExec * exec = nullptr;
                        ~SuperCpuWaitGuard() noexcept {
                            if (exec && exec->async_active()) {
                                try { exec->wait_async(); } catch (...) {}
                            }
                        }
                    } cpu_wait_guard;
                    std::vector<int> sw_cpu_out_asg;
                    if (sp_layer_cpu_ready && !scr_cold_ids.empty() &&
                        size_t(mi) < moe_slot_bytes.size() && moe_slot_bytes[size_t(mi)] > 0) {
                        std::vector<uint8_t> res_mask(size_t(E), 0u), in_tier_mask(size_t(E), 0u);
                        for (int e : res_uniq) if (e >= 0 && e < E) res_mask[size_t(e)] = 1u;
                        for (int e = 0; e < E; ++e) if (in_seed[size_t(e)]) res_mask[size_t(e)] = 1u;
                        for (int e : scr_cold_ids) if (e >= 0 && e < E) in_tier_mask[size_t(e)] = 1u;
                        const bool nvme_active = !lot_cold_ids.empty();
                        // The split and the thread count pick the output bits, so neither may look at the reads done so far.
                        const bool heavy_nvme = lot_cold_ids.size() >= 12u;
                        const int base_th = cpu_exec->threads();
                        // Solo pipeline prologue (rank 0 pass 0) and epilogue (last rank last pass) have no active
                        // peer rank, so keep full CPU threads; overlapped middle passes use disjoint per-rank slices.
                        const bool solo_edge = tp && ((tp->rank() == 0 && pass_i == 0) ||
                                                      (tp->rank() + 1 == tp->world() && p_last));
                        const int pipe_ranks = (passes.size() >= 2u && local_ranks >= 2 && !solo_edge) ? local_ranks : 1;
                        int cpu_pf_threads = heavy_nvme
                            ? ((base_th >= 4) ? std::max(2, base_th - 2) : base_th)
                            : base_th;
                        if (pipe_ranks > 1) cpu_pf_threads = std::max(1, cpu_pf_threads / pipe_ranks);
                        const double pcie_gbps = pcie_h2d_gbps > 0.0 ? pcie_h2d_gbps : 12.0;
                        const double gpu_eff_pcie = nvme_active ? pcie_gbps : (pcie_gbps * 0.78);
                        HostTierCpuTiming adj_cost{};
                        const HostTierCpuTiming * cpu_cost = nullptr;
                        if (size_t(mi) < moe_cpu_cost.size() && moe_cpu_cost[size_t(mi)].valid()) {
                            adj_cost = moe_cpu_cost[size_t(mi)];
                            // Account for reduced thread cap + shared DDR4 bandwidth when ReadPool + PCIe DMA
                            // (or overlapped multi-pass peer ranks) run concurrently.
                            const double th_scale = double(base_th) / double(cpu_pf_threads);
                            const double cont_scale =
                                th_scale * ((heavy_nvme || pipe_ranks > 1) ? 1.30 : (nvme_active ? 1.25 : 1.18));
                            adj_cost.pass_ms *= cont_scale;
                            adj_cost.tok_ms *= cont_scale;
                            cpu_cost = &adj_cost;
                        }
                        const int max_cpu_asgs = int(std::min<size_t>(sp.sw_cpu_cap, size_t(std::numeric_limits<int>::max())));
                        const std::vector<int> cpu_cand = host_tier_select_prefill_cpu_experts(
                            buckets, res_mask, in_tier_mask, mean_moe_slot_bytes(mi), cpu_pf_threads,
                            gpu_eff_pcie, disk_gbps, /*max_tok_per_expert=*/32, max_cpu_asgs, cpu_cost,
                            /*exclude_mask=*/nullptr, host_ddr_gbps / double(pipe_ranks));
                        if (!cpu_cand.empty()) {
                            std::vector<uint8_t> on_cpu(size_t(E), 0u);
                            for (int e : cpu_cand) on_cpu[size_t(e)] = 1u;
                            std::vector<HostTierCpuAssignment> cpu_asgs;
                            std::vector<int> gpu_scr_ids;
                            std::vector<const char *> gpu_scr_ptrs;
                            gpu_scr_ids.reserve(scr_cold_ids.size());
                            gpu_scr_ptrs.reserve(scr_cold_ptrs.size());
                            for (size_t i = 0; i < scr_cold_ids.size(); ++i) {
                                const int e = scr_cold_ids[i];
                                if (on_cpu[size_t(e)]) {
                                    for (int a : buckets[size_t(e)]) {
                                        cpu_asgs.push_back({a / K, int(cpu_asgs.size()), e, scr_cold_ptrs[i]});
                                        sw_cpu_out_asg.push_back(a);
                                    }
                                } else {
                                    gpu_scr_ids.push_back(e);
                                    gpu_scr_ptrs.push_back(scr_cold_ptrs[i]);
                                }
                            }
                            if (!cpu_asgs.empty()) {
                                scr_cold_ids = std::move(gpu_scr_ids);
                                scr_cold_ptrs = std::move(gpu_scr_ptrs);
                                sw_cache.cpu_out.copied.wait("nemochonk: super-window CPU outputs");
                                if (prof_sw) sw_cpu_exps += uint64_t(cpu_cand.size());
                                cpu_wait_guard.exec = cpu_exec.get();
                                cpu_exec->start_async_f16(moe_cpu_desc[size_t(mi)],
                                                          reinterpret_cast<const uint16_t *>(sp.h_lat_h), W,
                                                          std::move(cpu_asgs), sw_cache.cpu_out.host.data(), cpu_pf_threads);
                            }
                        }
                    }

                    auto finish_cpu_offload = [&]() {
                        if (sw_cpu_out_asg.empty()) return;
                        const auto t_cw0 = prof_sw ? SwClock::now() : SwClock::time_point{};
                        (void)cpu_exec->wait_async();
                        if (prof_sw) sw_cpu_wait_ms += sw_ms(t_cw0, SwClock::now());
                        const int n_cpu = int(sw_cpu_out_asg.size());
                        std::memcpy(sw_cache.cpu_asg.data(), sw_cpu_out_asg.data(), size_t(n_cpu) * sizeof(int));
                        const int step = std::max(1, sp.batch_cap);
                        for (int off = 0; off < n_cpu; off += step) {
                            const int cnt = std::min(step, n_cpu - off);
                            const int buf = int(slice_seq++ & 3u);
                            auto & meta = sw_cache.meta[size_t(buf)];
                            meta.copied.wait("nemochonk: super-window metadata");
                            nemochonk_check(cudaMemcpyAsync(expert_down_b,
                                                            sw_cache.cpu_out.host.data() + size_t(off) * size_t(L),
                                                            size_t(cnt) * size_t(L) * sizeof(__nv_bfloat16),
                                                            cudaMemcpyHostToDevice, s()),
                                            "uploading super-window CPU-lane outputs");
                            int * h_sorted = sp.sorted_scatter_map(buf);
                            nemochonk_fill_sorted_scatter_map(sw_cache.cpu_asg.data() + off, cnt, sp.batch_cap, h_sorted);
                            nemochonk_check(cudaMemcpyAsync(sp.d_scatter_asg[size_t(buf)], h_sorted,
                                                            size_t(cnt) * sizeof(int),
                                                            cudaMemcpyHostToDevice, s()),
                                            "uploading super-window CPU-lane assignment map");
                            nemochonk_check(cudaMemcpyAsync(sp.d_gather_tok[size_t(buf)], h_sorted + sp.batch_cap,
                                                            size_t(cnt) * sizeof(int), cudaMemcpyHostToDevice, s()),
                                            "uploading super-window CPU-lane sorted rows");
                            nemochonk_cuda::weighted_sorted_add_bf16_f32(expert_down_b, sp.d_scatter_asg[size_t(buf)],
                                                                         sp.d_gather_tok[size_t(buf)], sp.whole_weights,
                                                                         sp.whole_lat_acc, W, cnt, L, K, s());
                            meta.copied.record(s(), "nemochonk: super-window metadata");
                        }
                        sw_cache.cpu_out.copied.record(s(), "nemochonk: super-window CPU outputs");
                        sw_cpu_out_asg.clear();
                    };

                    auto run_res_lot = [&]() {
                        if (res_uniq.empty()) return;
                        const auto t_r0 = prof_sw ? SwClock::now() : SwClock::time_point{};
                        run_bank_lot(res_uniq, /*protect=*/false);
                        if (prof_sw) sw_res_ms += sw_ms(t_r0, SwClock::now());
                    };

                    size_t warm_ram_off = 0;
                    auto run_warm_ram_step = [&](size_t max_n) {
                        if (warm_ram_off >= warm_ram_lot.size() || max_n == 0) return;
                        const auto t_w0 = prof_sw ? SwClock::now() : SwClock::time_point{};
                        const size_t cnt = bank->fit_prefix(mi, warm_ram_lot, warm_ram_off, max_n);
                        std::vector<int> sub(warm_ram_lot.begin() + ptrdiff_t(warm_ram_off),
                                             warm_ram_lot.begin() + ptrdiff_t(warm_ram_off + cnt));
                        const auto lot_slots = bank->prepare_prefill_lot(mi, sub, 0, /*protect_scan=*/false);
                        warm_ram_off += cnt;
                        const size_t unpin_n = std::min(cnt, warm_pin_guard.ext_blocks.size());
                        if (unpin_n > 0) {
                            std::vector<int> sub_blocks(warm_pin_guard.ext_blocks.begin(),
                                                        warm_pin_guard.ext_blocks.begin() + ptrdiff_t(unpin_n));
                            warm_pin_guard.ext_blocks.erase(warm_pin_guard.ext_blocks.begin(),
                                                            warm_pin_guard.ext_blocks.begin() + ptrdiff_t(unpin_n));
                            bank->unpin_host_tier_ext(mi, sub_blocks);
                        }
                        run_loaded_lot(bank->up(), bank->down(), sub, lot_slots, bank_cap,
                                       [&]() { bank->wait_misses(); });
                        if (prof_sw) {
                            sw_ram_gpu_ms += sw_ms(t_w0, SwClock::now());
                            sw_ram_exps += uint64_t(cnt);
                        }
                    };
                    auto run_warm_ram_lot = [&]() {
                        while (warm_ram_off < warm_ram_lot.size()) run_warm_ram_step(16u);
                    };

                    if (prof_sw) {
                        sw_res_exps += uint64_t(res_uniq.size());
                        sw_ram_exps += uint64_t(scr_cold_ids.size());
                        sw_nvme_exps += uint64_t(lot_cold_ids.size());
                    }

                    if (use_nvme_pipe && !lot_cold_ids.empty()) {
                        // 3-stage interleaved NVMe -> PCIe -> GPU pipeline with multi-sub-wave NVMe batches
                        // (up to 24 experts per ReadPool barrier) + optional Pass-A pre-waves.

                        // Adopt completed and/or in-flight Pass-A nvme_stage[0..1] pre-waves targeting this layer.
                        std::array<std::vector<size_t>, 2> pre_keep_pos;
                        std::array<std::vector<int>, 2> pre_keep_ids;
                        {
                            std::vector<uint8_t> in_lot(size_t(E), 0u);
                            for (int e : lot_cold_ids) in_lot[size_t(e)] = 1u;
                            std::vector<uint8_t> in_pre_keep(size_t(E), 0u);
                            for (int sl = 0; sl < 2; ++sl) {
                                const bool is_inflight =
                                    pass_a_guard.job.active && pass_a_target_mi == mi && pa_active_slot == sl;
                                if (!pa_pre_done[size_t(sl)] && !is_inflight) continue;
                                for (size_t i = 0; i < pa_pre_ids[size_t(sl)].size(); ++i) {
                                    const int e = pa_pre_ids[size_t(sl)][i];
                                    if (e >= 0 && e < E && in_lot[size_t(e)] && !in_pre_keep[size_t(e)]) {
                                        pre_keep_pos[size_t(sl)].push_back(i);
                                        pre_keep_ids[size_t(sl)].push_back(e);
                                        in_pre_keep[size_t(e)] = 1u;
                                    }
                                }
                                if (!pre_keep_ids[size_t(sl)].empty()) {
                                    if (is_inflight) {
                                        pass_a_target_mi = -1;
                                        pa_active_slot = -1;
                                    }
                                } else if (is_inflight) {
                                    finish_pass_a_job(/*record_wait=*/false);
                                }
                            }
                            if (pass_a_guard.job.active &&
                                (pre_keep_ids[0].empty() || pa_pre_done[0]) &&
                                (pre_keep_ids[1].empty() || pa_pre_done[1])) {
                                finish_pass_a_job(/*record_wait=*/false);
                            }
                            if (!pre_keep_ids[0].empty() || !pre_keep_ids[1].empty()) erase_masked(lot_cold_ids, in_pre_keep);
                        }

                        std::vector<uint8_t> admit_mask(size_t(E), HostExpertTier::kAdmitInactive);
                        int cold_evict_budget = 0;
                        if (host_tier->frequency_admission() && !lot_cold_ids.empty()) {
                            for (int e = 0; e < E; ++e) {
                                if (!buckets[size_t(e)].empty()) admit_mask[size_t(e)] = HostExpertTier::kAdmitProtected;
                            }
                            const int layer_share = std::max(1, host_tier->layer_blocks_share(mi));
                            const size_t max_ev = incremental_warm
                                                      ? (W >= 1024 ? 4u : 2u)
                                                      : std::clamp<size_t>(size_t(layer_share / 8), 4u, 16u);
                            const auto ev_ids = pick_hot_cands(lot_cold_ids, max_ev,
                                                               /*require_hot=*/true, /*inc_warm=*/incremental_warm);
                            for (int e : ev_ids) admit_mask[size_t(e)] = HostExpertTier::kAdmitHotEvict;
                            cold_evict_budget = int(ev_ids.size());
                        }

                        const size_t nvme_batch = size_t(sp.nvme_wave_cap);
                        std::vector<BalancedWave> nvme_waves;
                        nvme_waves.reserve((lot_cold_ids.size() + nvme_batch - 1u) / nvme_batch + 2u);
                        // Fixed slot order (0 then 1) for deterministic Pass-A pre-waves, followed by remaining waves.
                        for (int sl = 0; sl < 2; ++sl) {
                            if (!pre_keep_ids[size_t(sl)].empty()) {
                                nvme_waves.push_back({0u, pre_keep_ids[size_t(sl)].size(), sl});
                            }
                        }
                        const size_t n_pre = nvme_waves.size();
                        int next_slot = nvme_waves.empty() ? 0 : (nvme_waves.back().slot ^ 1);
                        for (const auto & bw : plan_balanced_nvme_waves(lot_cold_ids.size(), nvme_batch)) {
                            nvme_waves.push_back({bw.begin, bw.count, next_slot});
                            next_slot ^= 1;
                        }
                        const size_t n_nvme_waves = nvme_waves.size();
                        cudaStream_t h2d_stream = bank_miss_stream ? bank_miss_stream : s();

                        auto launch_nvme_wave = [&](size_t nwi) {
                            const auto & ws = nvme_waves[nwi];
                            const int slot = ws.slot;
                            sw_cache.nvme[size_t(slot)].copied.wait("nemochonk: NVMe staging upload");
                            std::vector<int> we(lot_cold_ids.begin() + ptrdiff_t(ws.begin),
                                                lot_cold_ids.begin() + ptrdiff_t(ws.begin + ws.count));
                            bank->begin_host_tier_read_into(mi, we, sw_cache.nvme[size_t(slot)].host.data(),
                                                            sp.nvme_slot_stride, /*admit_free=*/true, pass_a_guard.job,
                                                            &cold_evict_budget, &admit_mask);
                        };

                        // Start first non-pre NVMe wave immediately before run_res_lot() when there are no Pass-A
                        // pre-waves (fixed logical launch point, independent of drive latency).
                        size_t launched_upto = n_pre;
                        if (n_pre == 0 && !pass_a_guard.job.active && launched_upto < n_nvme_waves) {
                            launch_nvme_wave(launched_upto);
                            ++launched_upto;
                        }

                        // Multi-sub-wave NVMe consumer: drains all `scr_half`-sized GPU sub-waves out of the
                        // completed NVMe buffer `slot` while `pass_a_guard.job` reads the next `nvme_batch`
                        // experts into `slot ^ 1` concurrently.
                        struct ReadyNvmeBuf {
                            int slot = -1;
                            std::vector<int> ids;
                            std::vector<const char *> ptrs;
                            std::vector<uint8_t> row_major;
                            SuperExtPinGuard pin_guard;
                            size_t next_off = 0;
                            bool active() const { return next_off < ids.size(); }
                        } ready_nvme;

                        struct StagedWave : ExpertWave<MixedExpertCache> { bool is_nvme = false; };
                        size_t scr_at = 0, nvme_wi = 0, plan_i = 0;
                        const size_t n_scr_waves = (scr_cold_ids.size() + size_t(scr_half) - 1u) / size_t(scr_half);
                        const std::vector<uint8_t> wave_plan =
                            nemochonk_plan_super_pass_b_waves(n_pre, n_nvme_waves, n_scr_waves);

                        auto maybe_launch_next_nvme = [&]() {
                            if (pass_a_guard.job.active || launched_upto >= n_nvme_waves) return;
                            const int sl = nvme_waves[launched_upto].slot;
                            if (ready_nvme.active() && ready_nvme.slot == sl) return;
                            // Do not overwrite an unconsumed pre-wave occupying `sl`.
                            for (size_t k = nvme_wi; k < launched_upto; ++k) {
                                if (nvme_waves[k].slot == sl) return;
                            }
                            launch_nvme_wave(launched_upto);
                            ++launched_upto;
                        };

                        auto adopt_pre_wave = [&](int slot, const std::vector<const char *> & src_ptrs,
                                                  const std::vector<uint8_t> & src_rm) {
                            ready_nvme.ids = std::move(pre_keep_ids[size_t(slot)]);
                            const auto & keep_pos = pre_keep_pos[size_t(slot)];
                            ready_nvme.ptrs.resize(keep_pos.size());
                            ready_nvme.row_major.assign(keep_pos.size(), 0u);
                            for (size_t i = 0; i < keep_pos.size(); ++i) {
                                const size_t pos_i = keep_pos[i];
                                ready_nvme.ptrs[i] = src_ptrs[pos_i];
                                if (pos_i < src_rm.size()) ready_nvme.row_major[i] = src_rm[pos_i];
                            }
                            pre_keep_pos[size_t(slot)].clear();
                        };

                        auto drain_ready_nvme_slice = [&](int grp, StagedWave & out) {
                            const size_t cnt = std::min(size_t(scr_half), ready_nvme.ids.size() - ready_nvme.next_off);
                            out.ids.assign(ready_nvme.ids.begin() + ptrdiff_t(ready_nvme.next_off),
                                           ready_nvme.ids.begin() + ptrdiff_t(ready_nvme.next_off + cnt));
                            std::vector<const char *> wp(ready_nvme.ptrs.begin() + ptrdiff_t(ready_nvme.next_off),
                                                         ready_nvme.ptrs.begin() + ptrdiff_t(ready_nvme.next_off + cnt));
                            const uint8_t * rm_p = (ready_nvme.row_major.size() >= ready_nvme.next_off + cnt)
                                                       ? (ready_nvme.row_major.data() + ready_nvme.next_off)
                                                       : nullptr;
                            out.batch = bank->stage_transient_scratch(mi, out.ids, wp, grp, rm_p);
                            ready_nvme.next_off += cnt;
                            if (ready_nvme.next_off >= ready_nvme.ids.size()) {
                                ready_nvme.pin_guard.unpin_now();
                                const int done_slot = ready_nvme.slot;
                                sw_cache.nvme[size_t(done_slot)].copied.record(h2d_stream, "nemochonk: NVMe staging upload");
                                ready_nvme.slot = -1;
                                ready_nvme.ids.clear();
                                ready_nvme.ptrs.clear();
                                ready_nvme.row_major.clear();
                                ready_nvme.next_off = 0;
                            }
                            out.is_nvme = true;
                            out.place();
                        };

                        auto stage_next_wave = [&](int grp, StagedWave & out) -> bool {
                            if (ready_nvme.active()) {
                                drain_ready_nvme_slice(grp, out);
                                return true;
                            }
                            maybe_launch_next_nvme();
                            if (plan_i >= wave_plan.size()) return false;
                            const bool take_nvme = (wave_plan[plan_i++] != 0u);
                            if (take_nvme) {
                                const size_t cur_nwi = nvme_wi++;
                                const auto & ws = nvme_waves[cur_nwi];
                                const int slot = ws.slot;
                                const bool is_pre = (cur_nwi < n_pre);

                                ready_nvme.slot = slot;
                                ready_nvme.next_off = 0;
                                if (is_pre && pa_pre_done[size_t(slot)]) {
                                    adopt_pre_wave(slot, pa_pre_ptrs[size_t(slot)], pa_pre_rm[size_t(slot)]);
                                } else {
                                    if (!is_pre && cur_nwi >= launched_upto) {
                                        launch_nvme_wave(cur_nwi);
                                        launched_upto = cur_nwi + 1;
                                    }
                                    const auto t_nw0 = prof_sw ? SwClock::now() : SwClock::time_point{};
                                    bank->finish_host_tier_read_into(pass_a_guard.job);
                                    if (prof_sw) sw_nvme_wait_ms += sw_ms(t_nw0, SwClock::now());

                                    ready_nvme.pin_guard.cache = bank.get();
                                    ready_nvme.pin_guard.layer = mi;
                                    ready_nvme.pin_guard.ext_blocks = std::move(pass_a_guard.job.ext_blocks);
                                    if (is_pre) {
                                        adopt_pre_wave(slot, pass_a_guard.job.ptrs, pass_a_guard.job.ptr_row_major);
                                    } else {
                                        ready_nvme.ids.assign(lot_cold_ids.begin() + ptrdiff_t(ws.begin),
                                                              lot_cold_ids.begin() + ptrdiff_t(ws.begin + ws.count));
                                        ready_nvme.ptrs = std::move(pass_a_guard.job.ptrs);
                                        ready_nvme.row_major = std::move(pass_a_guard.job.ptr_row_major);
                                    }
                                }
                                // Immediately launch next NVMe wave into slot ^ 1 while we drain all sub-waves of slot!
                                maybe_launch_next_nvme();
                                if (nvme_wi >= n_nvme_waves && !pass_a_guard.job.active && hot_lot.empty() &&
                                    warm_ram_off >= warm_ram_lot.size()) {
                                    launch_bg_cold_fill(blk + 1, sp.nvme_wave_cap);
                                }
                                drain_ready_nvme_slice(grp, out);
                                return true;
                            }
                            out.is_nvme = false;
                            return stage_expert_wave(*bank, mi, scr_cold_ids, scr_cold_ptrs, scr_half, grp, scr_at, out);
                        };

                        StagedWaves<MixedExpertCache, StagedWave> waves(*bank, [&](int grp) -> std::optional<StagedWave> {
                            StagedWave w;
                            if (!stage_next_wave(grp, w)) return std::nullopt;
                            return w;
                        });
                        // Deterministically overlap Wave 0 H2D DMA behind run_res_lot() whenever Wave 0 is in RAM
                        // (either a RAM scratch wave, or pre-wave 0 which Pass A already finished before pre-wave 1).
                        if (!res_uniq.empty() && !wave_plan.empty() && (wave_plan[0] == 0u || n_pre == 2u)) {
                            waves.begin();
                        }
                        run_res_lot();
                        waves.run([&](const StagedWave & w, int grp) {
                            const auto t_g0 = prof_sw ? SwClock::now() : SwClock::time_point{};
                            run_loaded_lot(w.batch.up, w.batch.down, w.ids, w.slots, scr_slots,
                                           [&]() { bank->wait_transient_scratch(grp); });
                            if (prof_sw) {
                                const double dt = sw_ms(t_g0, SwClock::now());
                                if (w.is_nvme) sw_nvme_gpu_ms += dt;
                                else sw_ram_gpu_ms += dt;
                            }
                        }, [&] {
                            // Deterministically interleave RAM-resident VRAM bank warmup chunks behind in-flight NVMe reads.
                            if (warm_ram_off < warm_ram_lot.size() && pass_a_guard.job.active) {
                                run_warm_ram_step(16u);
                            }
                        });
                        finish_cpu_offload();
                        pin_guard.unpin_now();
                        run_warm_ram_lot();
                        if (hot_lot.empty()) launch_bg_cold_fill(blk + 1, sp.nvme_wave_cap);
                    } else {
                        if (pass_a_guard.job.active) finish_pass_a_job(/*record_wait=*/false);
                        using ScrWave = ExpertWave<MixedExpertCache>;
                        size_t scr_at = 0;
                        StagedWaves<MixedExpertCache, ScrWave> waves(*bank, [&](int grp) -> std::optional<ScrWave> {
                            ScrWave w;
                            if (!stage_expert_wave(*bank, mi, scr_cold_ids, scr_cold_ptrs, scr_half, grp, scr_at, w)) return std::nullopt;
                            return w;
                        });
                        waves.begin();  // uploads while the resident experts compute

                        run_res_lot();
                        run_warm_ram_lot();
                        waves.run([&](const ScrWave & w, int grp) {
                            const auto t_g0 = prof_sw ? SwClock::now() : SwClock::time_point{};
                            run_loaded_lot(w.batch.up, w.batch.down, w.ids, w.slots, scr_slots,
                                           [&]() { bank->wait_transient_scratch(grp); });
                            if (prof_sw) sw_ram_gpu_ms += sw_ms(t_g0, SwClock::now());
                        });
                        // Join CPU-lane offload BEFORE unpinning HostTier blocks!
                        finish_cpu_offload();
                        pin_guard.unpin_now();

                        const int rem_blocks = (host_tier_enabled_in_bank && host_tier)
                            ? std::max(0, host_tier->class_active_blocks(mi))
                            : cold_wave;
                        const int avail_blocks = (host_tier_enabled_in_bank && host_tier)
                            ? std::max(1, rem_blocks / ((!host_tier_scan_bypass && host_tier_copy_back) ? 2 : 1))
                            : cold_wave;
                        int eff_lot = std::max(1, std::min(cold_wave, avail_blocks));
                        if (host_tier_scan_bypass) eff_lot = std::min(eff_lot, 8);
                        for (size_t off = 0, cnt = 0; off < lot_cold_ids.size(); off += cnt) {
                            cnt = bank->fit_prefix(mi, lot_cold_ids, off, size_t(eff_lot));
                            run_bank_lot({lot_cold_ids.begin() + ptrdiff_t(off), lot_cold_ids.begin() + ptrdiff_t(off + cnt)},
                                         protect_scan);
                        }
                    }

                    // Shared non-scan VRAM warmup epilogue for hot_lot (runs even when lot_cold_ids was empty).
                    for (size_t off = 0, cnt = 0; off < hot_lot.size(); off += cnt) {
                        cnt = bank->fit_prefix(mi, hot_lot, off, hot_lot.size());
                        run_bank_lot({hot_lot.begin() + ptrdiff_t(off), hot_lot.begin() + ptrdiff_t(off + cnt)},
                                     /*protect=*/false);
                    }
                }
                pending_moe = &w;
            }

            if ((!tp || tp->rank() == 0) && prefill_observer && full_total > 0) {
                const uint32_t layer_done = uint32_t(wpos) +
                    uint32_t(uint64_t(W) * uint64_t(blk - lo + 1) / uint64_t(cfg.n_layer));
                try { prefill_observer(layer_done, full_total, cached_tokens); } catch (...) {}
            }
        }
        if (pass_a_guard.job.active) finish_pass_a_job(/*record_wait=*/false);
        if (cpu_exec) cpu_exec->park();

        // ---------------- Finalize: Peer Relay Send OR Final Logits + MTP KV-Only Ingest ----------------
        const auto t_fin0 = prof_sw ? SwClock::now() : SwClock::time_point{};
        if (!in_vram_streams) sp.flush_h_out();
        auto for_each_finalize_sub = [&](auto && body) {
            const bool fin_ldq = M >= 2 && (pending_moe != nullptr || (hi == cfg.n_layer && mtp.loaded && ingest_mtp));
            nemochonk_detail::LayerDqScope ldq_scope(active_layer_dq, &sp.layer_dq, bank.get(), fin_ldq);
            int last_i8_wi = -1;
            for (int i = 0; i < M; ++i) if (subs[size_t(i)].second >= 64) last_i8_wi = i;
            if (async_stream_io && M > 0) sp.stage_h2d(async_dev_s, subs, 0, /*wait_d2h=*/false);
            for (int wi = 0; wi < M; ++wi) {
                if (active_layer_dq) {
                    active_layer_dq->read_only = (wi + 1 == M);
                    active_layer_dq->skip_i8_as_f16 = (wi < last_i8_wi);
                }
                const int woff = subs[size_t(wi)].first;
                const int nw = subs[size_t(wi)].second;
                const size_t cur_slot = size_t(wi & 1);
                ScopedStreamSlice stream_slice(
                    streams_buf,
                    async_stream_io
                        ? async_dev_s[cur_slot]
                        : (in_vram_streams ? (streams_base + size_t(woff) * h_stride) : streams_base));
                if (async_stream_io) {
                    sp.h2d_fence(cur_slot).before(s(), "nemochonk: finalize stream upload");
                    if (wi + 1 < M) sp.stage_h2d(async_dev_s, subs, wi + 1, /*wait_d2h=*/false);
                } else if (!in_vram_streams) {
                    sp.upload_h_sub(streams_buf, woff, nw, wi);
                }
                if (pending_moe) apply_pending_moe(*pending_moe, woff, nw);
                body(wi, woff, nw);
                if (async_stream_io && wi + 2 < M) {
                    sp.dev_comp[cur_slot].record(s(), "nemochonk: finalize stream compute");
                }
            }
            ldq_scope.end();
        };
        if (hi < cfg.n_layer) {
            for_each_finalize_sub([&](int, int, int nw) { relay_streams(/*send=*/true, nw); });
        }

        if (hi == cfg.n_layer) {
            if (mtp.loaded && ingest_mtp) {
                for_each_finalize_sub([&](int wi, int woff, int nw) {
                    nemochonk_cuda::hc_read_rmsnorm(streams_buf, hc_head_read, nullptr, nullptr, nullptr,
                                                    H, cfg.rms_eps, nw, s(), mtp.h_trunk_buf);
                    if (do_sample && wi + 1 == M) {
                        const float * last_stream = streams_buf + size_t(nw - 1) * h_stride;
                        const bool head_h = mat_wants_half(head, 1);
                        nemochonk_cuda::hc_read_rmsnorm(last_stream, hc_head_read, output_norm, x_buf,
                                                        head_h ? input_half : nullptr, H, cfg.rms_eps, 1, s());
                        project_head_rows(x_buf, head_h ? input_half : nullptr, scores, 1);
                    }
                    mtp_ingest_prefill(ids + woff, wpos + woff, nw);
                    if (sys_rel > 0 && woff + nw == sys_rel) {
                        nemochonk_check(cudaMemcpyAsync(pc_sys.mtp_h_ptr(), mtp.h_prev_last,
                                                        size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, s()),
                                        "saving mid-SW MTP sys snapshot");
                    }
                    if (anchor_rel > 0 && woff + nw == anchor_rel) {
                        nemochonk_check(cudaMemcpyAsync(pc_anchor.mtp_h_ptr(), mtp.h_prev_last,
                                                        size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, s()),
                                        "saving mid-SW MTP anchor snapshot");
                    }
                });
            } else if (do_sample) {
                float * last_stream = in_vram_streams ? (streams_base + size_t(W - 1) * h_stride) : streams_base;
                if (!in_vram_streams) sp.upload_h_sub(streams_buf, W - 1, 1, 0);
                if (pending_moe) apply_pending_moe(*pending_moe, W - 1, 1, last_stream);
                const bool head_h = mat_wants_half(head, 1);
                nemochonk_cuda::hc_read_rmsnorm(last_stream, hc_head_read, output_norm, x_buf,
                                                head_h ? input_half : nullptr, H, cfg.rms_eps, 1, s());
                project_head_rows(x_buf, head_h ? input_half : nullptr, scores, 1);
            }
        }

        if (do_sample) {
            sample_tokens(1, uint32_t(wpos + W), nullptr, &next, need_logits_on_rank0, client, /*is_prefill=*/true);
            if (hi < cfg.n_layer) synchronize_blocking("waiting for super-window peer relay send");
        } else if (hi < cfg.n_layer) {
            synchronize_blocking("waiting for super-window peer relay send");
        } else if (!p_last) {
            synchronize_blocking("waiting for super-window pass");
        } else {
            synchronize();
        }
        if (!p_last) {
            sp.drain_between_passes();
            if (tp && !tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
        }
        if (prof_sw) sw_fin_ms += sw_ms(t_fin0, SwClock::now());
        if (sys_rel > 0) {
            pc_sys.pos = uint32_t(sys_target);
            pc_sys.mtp_valid = snap_mtp_ok;
        }
        if (anchor_rel > 0) {
            pc_anchor.pos = uint32_t(anchor_target);
            pc_anchor.mtp_valid = snap_mtp_ok;
        }
        position = uint32_t(wpos + W);
        }  // for (pass_i)
        last_layer_dq_hits = sp.layer_dq.hits;
        last_layer_dq_aliased = sp.layer_dq.aliases_bank_scratch;
        if (prof_sw) {
            const double tot_ms = sw_ms(t_sw_start, SwClock::now());
            std::fprintf(stderr,
                         "nemochonk[sw_prof]: blocks %d..%d W=%d passes=%zu in_vram=%d wave=%d tot=%.0fms | "
                         "alloc=%.0fms pass_a=%.0fms pa_wait=%.0fms res=%.0fms ram_gpu=%.0fms cpu_wait=%.0fms nvme_wait=%.0fms nvme_gpu=%.0fms fin=%.0fms | "
                         "exps res=%llu ram=%llu cpu=%llu nvme=%llu pa_nvme=%llu | ldq=%llu/%llu(%s)\n",
                         lo, hi - 1, W_all, passes.size(), in_vram_streams ? 1 : 0, sp.nvme_wave_cap, tot_ms,
                         sw_alloc_ms, sw_pass_a_ms, sw_pass_a_wait_ms, sw_res_ms, sw_ram_gpu_ms, sw_cpu_wait_ms,
                         sw_nvme_wait_ms, sw_nvme_gpu_ms, sw_fin_ms,
                         static_cast<unsigned long long>(sw_res_exps),
                         static_cast<unsigned long long>(sw_ram_exps),
                         static_cast<unsigned long long>(sw_cpu_exps),
                         static_cast<unsigned long long>(sw_nvme_exps),
                         static_cast<unsigned long long>(sw_pass_a_nvme_exps),
                         static_cast<unsigned long long>(sp.layer_dq.hits),
                         static_cast<unsigned long long>(sp.layer_dq.misses),
                         sp.layer_dq.active() ? (sp.layer_dq.aliases_bank_scratch ? "scr" : "ded") : "off");
        }
        if (tp && !tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
        valid = true;
        return next;
    } catch (const PrefillCancelled &) {
        throw;
    } catch (...) {
        fail();
        throw;
    }
}

}  // namespace tqllm
