// Layer-outer super-window prefill for NemoChonk (reduces NVMe/PCIe cold-expert reloads by up to 32x).
#include "nemochonk_cuda_impl.hpp"
#include "nemochonk_super_work.hpp"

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
#include "tp_comm.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace tqllm {
namespace {

// Sort a merge batch's (assignment, source row) pairs by assignment into `map` (sorted ids at [0, n), rows at
// [cap, cap + n)) for weighted_sorted_add_bf16_f32: the FP32 merge order then depends only on routing.
void fill_sorted_scatter_map(const int * asg, int n, int cap, int * map) {
    std::vector<std::pair<int, int>> v(static_cast<size_t>(n));
    for (int r = 0; r < n; ++r) v[size_t(r)] = {asg[r], r};
    std::sort(v.begin(), v.end());
    for (int i = 0; i < n; ++i) {
        map[i] = v[size_t(i)].first;
        map[cap + i] = v[size_t(i)].second;
    }
}


using namespace tqllm_cuda;

using nemochonk_detail::SuperExtPinGuard;
using nemochonk_detail::SuperReadIntoGuard;
using nemochonk_detail::NemoChonkSuperWork;

template <class Score>
std::vector<int> take_top_scored(std::vector<std::pair<Score, int>> & cands, size_t max_n) {
    const size_t n_pick = std::min(cands.size(), max_n);
    if (n_pick > 0) {
        std::partial_sort(cands.begin(), cands.begin() + ptrdiff_t(n_pick), cands.end(),
                          [](const auto & a, const auto & b) {
                              return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
                          });
    }
    std::vector<int> picked;
    picked.reserve(n_pick);
    for (size_t i = 0; i < n_pick; ++i) picked.push_back(cands[i].second);
    return picked;
}
}  // namespace

bool NemoChonkCuda::scan_super_moe(bool & local_has_partial, size_t * unbuilt_bank_b) const {
    local_has_partial = false;
    if (unbuilt_bank_b) *unbuilt_bank_b = 0;
    for (int blk = lo; blk < hi; ++blk) {
        const auto & w = local[size_t(blk - lo)];
        if (!w.has_moe) continue;
        if (w.float_experts[0].p != nullptr || !bank) return false;
        const int mi = w.moe_idx;
        if (mi < 0 || size_t(mi) >= moe_res_first_eligible.size() || !moe_res_first_eligible[size_t(mi)])
            return false;
        const int cap = bank->slots(mi);
        if (cap < cfg.n_expert) local_has_partial = true;
        if (unbuilt_bank_b && !bank->bank_ready(mi) &&
            size_t(mi) < moe_slot_bytes.size() && moe_slot_bytes[size_t(mi)] > 0) {
            *unbuilt_bank_b += moe_slot_bytes[size_t(mi)] * size_t(cap) + kExpertBankMaxPadding;
        }
    }
    if (unbuilt_bank_b && mtp.loaded && mtp.layer.has_moe && !mtp.layer.float_experts[0].p && bank) {
        const int mi = mtp.layer.moe_idx;
        if (mi >= 0 && !bank->bank_ready(mi) &&
            size_t(mi) < moe_slot_bytes.size() && moe_slot_bytes[size_t(mi)] > 0) {
            *unbuilt_bank_b += moe_slot_bytes[size_t(mi)] * size_t(bank->slots(mi)) + kExpertBankMaxPadding;
        }
    }
    return true;
}

bool NemoChonkCuda::prompt_wants_super_window(int total) const {
    if (total < kNemoChonkSuperMinSingleChunk || !has_mma_m16n8()) return false;
    bool local_has_partial = false;
    const bool can_super = scan_super_moe(local_has_partial);
    const bool offload = sw_host_tier_offload();
    const bool local_want_multi = local_has_partial && (!host_tier_enabled_in_bank || offload);
    const bool local_want_single = local_has_partial && sw_nvme_wave_slots() > 0;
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

int NemoChonkCuda::choose_super_window(int total) const {
    if (total < kNemoChonkSuperMinSingleChunk || !has_mma_m16n8()) return 0;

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

    size_t free_vram = device_free_bytes();
    if (free_vram < unbuilt_bank_b + lazy_idx_b + (size_t(320) << 20)) {
        const_cast<NemoChonkCuda *>(this)->trim_cuda_mempool();
        free_vram = device_free_bytes();
    }
    const size_t eff_free_vram = free_vram > (unbuilt_bank_b + lazy_idx_b)
                                     ? (free_vram - unbuilt_bank_b - lazy_idx_b)
                                     : 0;
    const size_t local_ranks = size_t(std::max(1, tp ? tp->local_ranks() : 1));
    const size_t avail_host = host_available_ram_bytes() / local_ranks;
    const bool multi_gpu = tp && tp->world() > 1;
    const int max_win = kNemoChonkSuperMaxPartialRam;

    const size_t max_slot_b = max_moe_slot_bytes;
    const size_t stride_est = max_slot_b ? ((max_slot_b + 4095u) & ~size_t(4095u)) : 0u;
    const int wave_slots = sw_nvme_wave_slots();
    const int scr_half_est = host_tier_partial_ram ? wave_slots : 0;
    const int target_wave = (scr_half_est > 0 && stride_est > 0)
                                ? std::max(scr_half_est, 24)
                                : 0;
    const bool have_nvme_ring = (target_wave > 0 && sw_cache.nvme_cap >= target_wave &&
                                 sw_cache.nvme_stride >= stride_est && sw_cache.nvme[0].get() && sw_cache.nvme[1].get());
    const bool have_min_nvme_ring = (scr_half_est > 0 && sw_cache.nvme_cap >= scr_half_est &&
                                     sw_cache.nvme_stride >= stride_est && sw_cache.nvme[0].get() && sw_cache.nvme[1].get());
    const uint64_t nvme_ring_b = (target_wave > 0 && !have_nvme_ring)
                                     ? 2u * uint64_t(target_wave) * uint64_t(stride_est)
                                     : 0u;
    const uint64_t nvme_min_ring_b = (scr_half_est > 0 && !have_min_nvme_ring)
                                         ? 2u * uint64_t(scr_half_est) * uint64_t(stride_est)
                                         : 0u;
    const bool single_mode = (total <= chunk);
    const bool local_wants_single = single_mode && local_has_partial && wave_slots > 0;

    auto try_win = [&](uint64_t ring_b, bool single) {
        return nemochonk_choose_super_window(total, chunk, max_win, cfg.hidden, cfg.hc_mult,
                                             cfg.moe_latent_dim, cfg.n_expert_used,
                                             uint64_t(eff_free_vram), uint64_t(avail_host),
                                             cfg.n_expert, ring_b,
                                             /*allow_single_chunk=*/single,
                                             /*single_chunk_in_vram=*/single);
    };
    int local_w = can_super ? try_win(nvme_ring_b, single_mode) : 0;
    if (can_super && local_w == 0 && nvme_min_ring_b < nvme_ring_b) {
        local_w = try_win(nvme_min_ring_b, single_mode);
    }
    if (can_super && local_w == 0 && nvme_ring_b > 0 && !single_mode) {
        // Optional NVMe staging falls back cleanly on OOM; never force tight-RAM hosts out of multi-chunk super-window.
        local_w = try_win(0u, false);
    }

    if (!multi_gpu) {
        if (single_mode) return (local_wants_single && local_w >= kNemoChonkSuperMinSingleChunk) ? local_w : 0;
        return (local_needs_super && local_w > chunk) ? local_w : 0;
    }

    struct SuperVote { int32_t max_w; int32_t want; int32_t want_single; };
    const SuperVote mine{int32_t(local_w), local_needs_super ? 1 : 0, local_wants_single ? 1 : 0};
    std::vector<SuperVote> all(size_t(tp->world()));
    tp->ctl_all_gather(&mine, all.data(), sizeof(SuperVote));
    std::vector<int32_t> widths{int32_t(total)};
    bool any_want = false;
    bool any_want_single = false;
    for (const auto & v : all) {
        widths.push_back(v.max_w);
        if (v.want != 0) any_want = true;
        if (v.want_single != 0) any_want_single = true;
    }
    if (single_mode) return any_want_single ? agreed_prefill_window(widths, kNemoChonkSuperMinSingleChunk - 1) : 0;
    return any_want ? agreed_prefill_window(widths, chunk) : 0;
}

uint32_t NemoChonkCuda::prefill_super_window(const uint32_t * ids, int wpos, int W, bool do_sample,
                                             bool need_logits_on_rank0, bool client, bool ingest_mtp,
                                             uint32_t full_total, uint32_t cached_tokens,
                                             size_t sys_target, size_t anchor_target) {
    require_usable();
    if (tp && !tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
    valid = false;
    pending_async_promotes.clear();

    // Declare RAII work buffers BEFORE `try` so `catch -> fail() -> drain_streams()` finishes all
    // in-flight CUDA kernels/DMAs before device and pinned-host buffers are freed.
    NemoChonkSuperWork sp;
    try {
        ensure_kv_mapped(wpos + W);
        const int H = cfg.hidden, S = cfg.hc_mult, L = cfg.moe_latent_dim;
        const int E = cfg.n_expert, K = cfg.n_expert_used, F = cfg.ff_exp_default;
        const size_t h_stride = size_t(S) * size_t(H);
        const size_t max_slot_b = max_moe_slot_bytes;
        const int nvme_wave_slots = host_tier_partial_ram ? sw_nvme_wave_slots() : 0;

        // Mid-super-window prefix snapshot offsets (captured on-the-fly during Pass A / Finalize so
        // `[INST]` / `[/INST]` boundaries never split a super-window into two NVMe scans).
        const int sys_rel = (prompt_cache_on && sys_target > size_t(wpos) && sys_target < size_t(wpos + W))
                                ? int(sys_target - size_t(wpos))
                                : 0;
        const int anchor_rel = (prompt_cache_on && anchor_target > size_t(wpos) && anchor_target < size_t(wpos + W))
                                   ? int(anchor_target - size_t(wpos))
                                   : 0;
        if (sys_rel > 0) {
            ensure_prefix_snap_buf(pc_sys);
            pc_sys.pos = 0;
            pc_sys.mtp_valid = false;
        }
        if (anchor_rel > 0) {
            ensure_prefix_snap_buf(pc_anchor);
            pc_anchor.pos = 0;
            pc_anchor.mtp_valid = false;
        }

        std::vector<int> cuts;
        if (sys_rel > 0) cuts.push_back(sys_rel);
        if (anchor_rel > 0 && anchor_rel != sys_rel) cuts.push_back(anchor_rel);
        std::sort(cuts.begin(), cuts.end());
        cuts.push_back(W);
        std::vector<std::pair<int, int>> subs;
        int cur_off = 0;
        for (int cut : cuts) {
            while (cur_off < cut) {
                const int nw = std::min(chunk, cut - cur_off);
                subs.emplace_back(cur_off, nw);
                cur_off += nw;
            }
        }
        const int M = int(subs.size());
        const bool prof_sw = debug_on("profile");
        using SwClock = std::chrono::steady_clock;
        auto sw_ms = [](SwClock::time_point a, SwClock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto t_sw_start = prof_sw ? SwClock::now() : SwClock::time_point{};
        double sw_alloc_ms = 0.0, sw_pass_a_ms = 0.0, sw_pass_a_wait_ms = 0.0, sw_res_ms = 0.0;
        double sw_nvme_wait_ms = 0.0, sw_nvme_gpu_ms = 0.0, sw_ram_gpu_ms = 0.0, sw_cpu_wait_ms = 0.0, sw_fin_ms = 0.0;
        uint64_t sw_res_exps = 0, sw_ram_exps = 0, sw_cpu_exps = 0, sw_nvme_exps = 0, sw_pass_a_nvme_exps = 0;

        // Any window with W <= chunk stays resident in GPU `streams_buf` (zero h_host, zero D2H/H2D bounce).
        // For medium windows (chunk < W <= 6144), keep streams resident in a temporary VRAM allocation when
        // free VRAM has >= 320 MiB headroom above unbuilt banks + lazy KV pads (eliminates 100% of PCIe/CPU
        // stream bounce across all 52 layers on incremental prefills).
        const uint32_t sw_horizon = uint32_t(wpos + W);
        bool in_vram_streams = (W <= chunk);
        if (!in_vram_streams && W <= 6144) {
            const size_t stream_vram_b = size_t(W) * h_stride * sizeof(float);
            size_t free_v = device_free_bytes();
            const size_t unbuilt_b = unbuilt_planned_bytes();
            const size_t lazy_b = remaining_lazy_vram_pad(sw_horizon);
            const size_t keep_pad = std::max(size_t(320) << 20, unbuilt_b + lazy_b + (size_t(256) << 20));
            if (free_v <= keep_pad + stream_vram_b) {
                trim_cuda_mempool();
                free_v = device_free_bytes();
            }
            if (free_v > keep_pad + stream_vram_b) {
                void * p = nullptr;
                if (cudaMallocAsync(&p, stream_vram_b, s()) == cudaSuccess && p) {
                    sp.vram_streams_mem = NemoChonkAsyncAlloc(p, NemoChonkAsyncFree{s()});
                    sp.vram_streams = static_cast<float *>(p);
                    in_vram_streams = true;
                } else {
                    (void)cudaGetLastError();
                    if (cudaMalloc(&p, stream_vram_b) == cudaSuccess && p) {
                        sp.vram_streams_mem = NemoChonkAsyncAlloc(p, NemoChonkAsyncFree{nullptr});
                        sp.vram_streams = static_cast<float *>(p);
                        in_vram_streams = true;
                    } else {
                        (void)cudaGetLastError();
                    }
                }
            }
        }
        constexpr int kSwCpuMaxTokens = 16384;
        bool any_cpu_layer = false;
        if (W <= kSwCpuMaxTokens && cpu_exec && host_tier_enabled_in_bank && host_tier) {
            for (int blk = lo; blk < hi; ++blk) {
                const auto & lw = local[size_t(blk - lo)];
                if (lw.has_moe && !lw.float_experts[0].p && cpu_lane_active(lw.moe_idx)) {
                    any_cpu_layer = true;
                    break;
                }
            }
        }
        cudaStream_t copy_s = bank_miss_stream ? bank_miss_stream : (miss_stream ? miss_stream.get() : s());
        bool allow_streams_alt = false;
        if (!in_vram_streams && copy_s != s() && M >= 2) {
            const size_t alt_b = size_t(chunk) * h_stride * sizeof(float);
            const size_t free_v = device_free_bytes();
            const size_t need_pad = unbuilt_planned_bytes() + remaining_lazy_vram_pad(sw_horizon) + (size_t(160) << 20);
            if (free_v > need_pad + alt_b) allow_streams_alt = true;
        }
        sp.allocate(W, chunk, H, S, L, E, K, s(), copy_s, sw_cache, nvme_wave_slots, max_slot_b,
                    in_vram_streams, any_cpu_layer, pinned_cpu_x, M, allow_streams_alt);
        struct TempDequantScratchGuard {
            __half *& ptr; size_t & elems; __half * orig_ptr; size_t orig_elems;
            MixedExpertCache * cache = nullptr; bool attached_scratch = false;
            ~TempDequantScratchGuard() noexcept {
                if (attached_scratch && cache) cache->detach_external_transient_scratch();
                ptr = orig_ptr; elems = orig_elems;
            }
        } temp_dq_guard{dequant_half, dequant_half_elems, dequant_half, dequant_half_elems, bank.get(), false};
        const bool want_dq = (!dequant_half && dequant_half_max_elems > 0 && W > 288);
        const bool want_ext_scr = (bank && bank->transient_scratch_slots() == 0 && sw_transient_slots >= 2 &&
                                   max_slot_b > 0 && host_tier_enabled_in_bank && host_tier);
        size_t sw_lazy_pad = remaining_lazy_vram_pad(sw_horizon);
        if (!gdp_states.empty() && !verify_snapshots_ready) {
            const size_t snap_b = gdp_states.size() * gdp_verify_snapshot_bytes_per_layer(cfg);
            sw_lazy_pad = (sw_lazy_pad > snap_b) ? (sw_lazy_pad - snap_b) : 0u;
        }
        const size_t borrow_pad = unbuilt_planned_bytes() + sw_lazy_pad +
                                  nemochonk_indexer_shrink_keep(bank_keep_free, kNemoChonkMinDecodeReserve);
        const bool shared_dq_scratch = sp.borrow_dequant_and_scratch(
            want_dq, dequant_half_max_elems, want_ext_scr, sw_transient_slots, max_slot_b,
            device_free_bytes(), borrow_pad,
            dequant_half, dequant_half_elems, bank.get(), temp_dq_guard.attached_scratch);
        if (any_mmq_experts && sp.batch_cap > 0) {
            const size_t mq_x_b = (L % 128 == 0) ? tqllm_cuda::mmq_act_bytes(sp.batch_cap, L) : 0u;
            const size_t mq_a_b = (F % 128 == 0) ? tqllm_cuda::mmq_act_bytes(sp.batch_cap, F) : 0u;
            const size_t need_mq_b = std::max(mq_x_b, mq_a_b);
            const int need_tiles = std::max(E, tqllm_cuda::mmq_device_tiles_bound(sp.batch_cap, E, 8));
            sp.attach_mmq_scratch(need_mq_b, need_tiles,
                                  i8_gemm ? static_cast<void *>(i8_gemm->w8()) : nullptr, i8_max_w,
                                  device_free_bytes(), borrow_pad);
        }
        const bool async_stream_io =
            (!in_vram_streams && sp.streams_alt != nullptr && (sp.h_host_reg || sp.h_stage_ready) && copy_s != s());
        const bool sw_cpu_ready = any_cpu_layer && sp.h_lat_h && sp.h_cpu_out && sp.h_cpu_asg && sp.sw_cpu_cap > 0;
        if (prof_sw) sw_alloc_ms = sw_ms(t_sw_start, SwClock::now());
        struct ScopedStreamSlice {
            float *& ref;
            float * orig;
            ScopedStreamSlice(float *& r, float * next) noexcept : ref(r), orig(r) { ref = next; }
            ~ScopedStreamSlice() noexcept { ref = orig; }
        };
        float * const streams_base = (in_vram_streams && sp.vram_streams) ? sp.vram_streams : streams_buf;

        if (wpos == 0) reset_recurrent_state();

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

        auto sync_event_polling = [](cudaEvent_t ev, const char * what, const std::function<void()> & poll_fn) {
            if (!poll_fn) {
                nemochonk_check(cudaEventSynchronize(ev), what);
                return;
            }
            for (;;) {
                const cudaError_t st = cudaEventQuery(ev);
                if (st == cudaSuccess) return;
                if (st != cudaErrorNotReady) nemochonk_check(st, what);
                poll_fn();
                std::this_thread::sleep_for(std::chrono::microseconds(25));
            }
        };

        auto finish_h_out_slot = [&](size_t b, const char * what, const std::function<void()> & poll_fn = {}) {
            if (!sp.h_out_pending[b]) return;
            sync_event_polling(sp.h_out_ev[b], what, poll_fn);
            std::memcpy(sp.h_host + size_t(sp.h_out_woff[b]) * h_stride,
                        sp.h_out_stage[b],
                        size_t(sp.h_out_nw[b]) * h_stride * sizeof(float));
            sp.h_out_pending[b] = false;
        };
        auto flush_h_out = [&]() {
            if (sp.h_host_reg) {
                for (int b = 0; b < 2; ++b) {
                    if (!sp.dev_d2h_pending[size_t(b)]) continue;
                    nemochonk_check(cudaEventSynchronize(sp.dev_d2h_ev[size_t(b)].get()),
                                    "waiting for direct super-window stream D2H");
                    sp.dev_d2h_pending[size_t(b)] = false;
                }
                return;
            }
            if (!sp.h_stage_ready) return;
            for (int b = 0; b < 2; ++b) {
                finish_h_out_slot(size_t(b), "waiting for super-window stream D2H staging");
            }
        };
        auto upload_h_sub = [&](int woff, int nw, int slot_idx, const std::function<void()> & poll_fn = {}) {
            const size_t bytes = size_t(nw) * h_stride * sizeof(float);
            if (!sp.h_stage_ready) {
                nemochonk_check(cudaMemcpyAsync(streams_buf, sp.h_host + size_t(woff) * h_stride, bytes,
                                                cudaMemcpyHostToDevice, s()),
                                "uploading super-window streams");
                return;
            }
            const size_t b = size_t(slot_idx & 1);
            if (sp.h_in_pending[b]) {
                sync_event_polling(sp.h_in_ev[b], "waiting for prior super-window stream H2D staging", poll_fn);
                sp.h_in_pending[b] = false;
            }
            std::memcpy(sp.h_in_stage[b], sp.h_host + size_t(woff) * h_stride, bytes);
            nemochonk_check(cudaMemcpyAsync(streams_buf, sp.h_in_stage[b], bytes, cudaMemcpyHostToDevice, s()),
                            "uploading super-window streams");
            nemochonk_check(cudaEventRecord(sp.h_in_ev[b], s()), "recording super-window stream H2D");
            sp.h_in_pending[b] = true;
        };
        auto save_h_sub = [&](int dst_woff, int nw, int slot_idx, int src_tok_off = 0,
                              const std::function<void()> & poll_fn = {}) {
            const size_t bytes = size_t(nw) * h_stride * sizeof(float);
            const float * src_dev = streams_buf + size_t(src_tok_off) * h_stride;
            if (!sp.h_stage_ready) {
                nemochonk_check(cudaMemcpyAsync(sp.h_host + size_t(dst_woff) * h_stride, src_dev, bytes,
                                                cudaMemcpyDeviceToHost, s()),
                                "saving super-window streams");
                return;
            }
            const size_t b = size_t(slot_idx & 1);
            finish_h_out_slot(b, "waiting for prior super-window stream D2H staging", poll_fn);
            nemochonk_check(cudaMemcpyAsync(sp.h_out_stage[b], src_dev, bytes, cudaMemcpyDeviceToHost, s()),
                            "saving super-window streams");
            nemochonk_check(cudaEventRecord(sp.h_out_ev[b], s()), "recording super-window stream D2H");
            sp.h_out_woff[b] = dst_woff;
            sp.h_out_nw[b] = nw;
            sp.h_out_pending[b] = true;
        };

        // Router-guided Pass-A NVMe overlap state: once sub-chunk 0's router IDs land in sp.pinned_ids,
        // reads ONLY confirmed-active cold experts of the current MoE layer into free HostTier blocks
        // and both nvme_stage[0..1] pre-wave buffers in parallel with Pass A (mixer + shared FFN).
        // Zero blind reads, zero wasted NVMe I/O, and multi-GPU NVMe stays strictly serialized after R0 relay.
        const bool sw_nvme_eligible = sw_host_tier_offload();
        const bool can_pass_a_nvme = sp.nvme_stage_ready && sw_nvme_eligible &&
                                     host_tier_enabled_in_bank && host_tier && bank &&
                                     (bank->transient_scratch_slots() >= 2);
        SuperReadIntoGuard pass_a_guard{bank.get(), {}};
        int pass_a_target_mi = -1;
        bool pass_a_is_cold_fill = false;
        int pa_active_slot = -1;  // -1: cold-fill into HostTier; 0 or 1: pre-wave into sp.nvme_stage[slot]
        std::array<std::vector<int>, 2> pa_pre_ids;
        std::array<std::vector<const char *>, 2> pa_pre_ptrs;
        std::array<std::vector<uint8_t>, 2> pa_pre_rm;
        std::array<bool, 2> pa_pre_done{false, false};
        bool nvme_rank_turn = (lo == 0);

        auto finish_pass_a_job = [&](bool record_wait, bool preserve_pre_slot = false) {
            if (!pass_a_guard.job.active) return;
            const auto t_w0 = (prof_sw && record_wait) ? SwClock::now() : SwClock::time_point{};
            bank->finish_host_tier_read_into(pass_a_guard.job);
            if (prof_sw && record_wait) sw_pass_a_wait_ms += sw_ms(t_w0, SwClock::now());
            if (!pass_a_guard.job.ext_blocks.empty() && pass_a_target_mi >= 0) {
                bank->unpin_host_tier_ext(pass_a_target_mi, pass_a_guard.job.ext_blocks);
                pass_a_guard.job.ext_blocks.clear();
            }
            if (preserve_pre_slot && !pass_a_is_cold_fill && (pa_active_slot == 0 || pa_active_slot == 1)) {
                pa_pre_ptrs[size_t(pa_active_slot)] = std::move(pass_a_guard.job.ptrs);
                pa_pre_rm[size_t(pa_active_slot)] = std::move(pass_a_guard.job.ptr_row_major);
                pa_pre_done[size_t(pa_active_slot)] = true;
            }
            pass_a_target_mi = -1;
            pass_a_is_cold_fill = false;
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
            for (int blk2 = start_blk; blk2 < hi; ++blk2) {
                const auto & lw2 = local[size_t(blk2 - lo)];
                if (!lw2.has_moe || lw2.float_experts[0].p) continue;
                const int mi2 = lw2.moe_idx;
                if (mi2 >= 0 && size_t(mi2) < bg_cold_exhausted.size() && !bg_cold_exhausted[size_t(mi2)] &&
                    host_tier->has_layer(mi2) &&
                    host_tier->layer_resident(mi2) < host_tier->layer_blocks_share(mi2) &&
                    host_tier->safe_free_blocks(mi2) > 0) {
                    return mi2;
                }
            }
            if (mtp.loaded && mtp.layer.has_moe && !mtp.layer.float_experts[0].p) {
                const int mi2 = mtp.layer.moe_idx;
                if (mi2 >= 0 && size_t(mi2) < bg_cold_exhausted.size() && !bg_cold_exhausted[size_t(mi2)] &&
                    host_tier->has_layer(mi2) &&
                    host_tier->layer_resident(mi2) < host_tier->layer_blocks_share(mi2) &&
                    host_tier->safe_free_blocks(mi2) > 0) {
                    return mi2;
                }
            }
            return -1;
        };
        auto launch_bg_cold_fill = [&](int start_blk, int wave_cap) {
            if (!can_pass_a_nvme || !nvme_rank_turn || W < 4096 || !host_tier || !bank) return;
            if (pass_a_guard.job.active && bank->host_tier_read_into_done(pass_a_guard.job)) {
                finish_pass_a_job(/*record_wait=*/false);
            }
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
                std::vector<int> fill_ids;
                fill_ids.reserve(size_t(need));
                for (; bg_cold_e < E && int(fill_ids.size()) < need; ++bg_cold_e) {
                    if (b_ready && bank->resident(bg_cold_mi, bg_cold_e)) continue;
                    if (host_tier->peek(bg_cold_mi, bg_cold_e) >= 0) continue;
                    fill_ids.push_back(bg_cold_e);
                }
                if (fill_ids.empty()) {
                    if (size_t(bg_cold_mi) < bg_cold_exhausted.size()) bg_cold_exhausted[size_t(bg_cold_mi)] = 1u;
                    bg_cold_mi = -1;
                    continue;
                }
                if (prof_sw) sw_pass_a_nvme_exps += uint64_t(fill_ids.size());
                bank->begin_host_tier_read_into(bg_cold_mi, fill_ids, nullptr, 0, /*admit_free=*/true, pass_a_guard.job);
                pass_a_target_mi = bg_cold_mi;
                pass_a_is_cold_fill = true;
                pa_active_slot = -1;
                return;
            }
        };

        std::vector<std::vector<int>> buckets_pool(static_cast<size_t>(E));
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
            if (blk > lo && !in_vram_streams) flush_h_out();
            // Let pure HostTier cold-fill jobs keep streaming across layer boundaries until Pass B reaps them.
            if (pass_a_guard.job.active && !pass_a_is_cold_fill) finish_pass_a_job(/*record_wait=*/false);
            else if (pass_a_guard.job.active && bank->host_tier_read_into_done(pass_a_guard.job)) finish_pass_a_job(/*record_wait=*/false);
            clear_pass_a_pre_slots();
            const auto & w = local[size_t(blk - lo)];
            const bool is_banked_moe = w.has_moe && w.float_experts[0].p == nullptr && bank != nullptr;
            const bool skip_final_moe = is_banked_moe && (blk + 1 == hi) && (hi == cfg.n_layer) &&
                                        !do_sample && !(mtp.loaded && ingest_mtp);
            const bool need_full_h_d2h = !in_vram_streams &&
                                         ((blk + 1 < hi) || (hi < cfg.n_layer) || (mtp.loaded && ingest_mtp));

            const bool layer_pa_nvme = is_banked_moe && !skip_final_moe && M >= 2 && can_pass_a_nvme &&
                                       w.moe_idx >= 0 && size_t(w.moe_idx) < moe_slot_bytes.size() &&
                                       moe_slot_bytes[size_t(w.moe_idx)] > 0 &&
                                       moe_slot_bytes[size_t(w.moe_idx)] <= sp.nvme_slot_stride;
            std::vector<uint32_t> pa_routed_cnt;
            std::vector<uint8_t> pa_queued;
            if (layer_pa_nvme) {
                pa_routed_cnt.assign(size_t(E), 0u);
                pa_queued.assign(size_t(E), 0u);
            }
            int pa_sub_synced = 0;
            int pa_gpu_wi = 0;
            int pa_recorded_wi = 0;

            auto poll_pass_a_router_nvme = [&]() {
                if (!layer_pa_nvme || !nvme_rank_turn) return;
                const int mi = w.moe_idx;
                // Advance real-time GPU sub-chunk progress and accumulate router counts across every completed sub-chunk.
                while (pa_gpu_wi < pa_recorded_wi &&
                       cudaEventQuery(sp.sub_done_ev[size_t(pa_gpu_wi)].get()) == cudaSuccess) {
                    const int end_a = (subs[size_t(pa_gpu_wi)].first + subs[size_t(pa_gpu_wi)].second) * K;
                    for (int a = pa_sub_synced; a < end_a; ++a) {
                        const int e = sp.pinned_ids[a];
                        if (e >= 0 && e < E) ++pa_routed_cnt[size_t(e)];
                    }
                    pa_sub_synced = end_a;
                    ++pa_gpu_wi;
                }
                if (pass_a_guard.job.active && bank->host_tier_read_into_done(pass_a_guard.job)) {
                    finish_pass_a_job(/*record_wait=*/false, /*preserve_pre_slot=*/true);
                }
                if (pass_a_guard.job.active || pa_sub_synced <= 0) return;

                const bool b_ready = bank->bank_ready(mi);
                const int share = host_tier->layer_blocks_share(mi);
                const int cur_res = host_tier->layer_resident(mi);
                const int safe_free = host_tier->safe_free_blocks(mi);

                // Select highest-frequency confirmed-active cold experts first so cold seed_lot hits 100% RAM
                // and hot experts land in HostTier RAM for decode.
                auto pick_pa_top = [&](int need) {
                    std::vector<std::pair<uint32_t, int>> cands;
                    cands.reserve(size_t(E));
                    for (int e = 0; e < E; ++e) {
                        const uint32_t cnt = pa_routed_cnt[size_t(e)];
                        if (cnt == 0u || pa_queued[size_t(e)]) continue;
                        if (b_ready && bank->resident(mi, e)) continue;
                        if (host_tier->peek(mi, e) >= 0) continue;
                        cands.push_back({cnt, e});
                    }
                    return take_top_scored(cands, size_t(std::max(0, need)));
                };

                // Case A: Confirmed-active cold fill into free HostTier blocks while >= 2 sub-chunks remain on
                // the GPU (48-expert waves early, 24 near tail); on the final sub-chunk, fall through to Case B.
                if (pa_gpu_wi + 1 < M && cur_res < share && safe_free > 0) {
                    const int wave_cap = (pa_gpu_wi + 4 < M) ? std::max(sp.nvme_wave_cap, 48) : sp.nvme_wave_cap;
                    const int need = std::min({wave_cap, share - cur_res, safe_free});
                    auto fill_ids = pick_pa_top(need);
                    if (!fill_ids.empty()) {
                        for (int e : fill_ids) pa_queued[size_t(e)] = 1u;
                        if (prof_sw) sw_pass_a_nvme_exps += uint64_t(fill_ids.size());
                        bank->begin_host_tier_read_into(mi, fill_ids, nullptr, 0, /*admit_free=*/true,
                                                        pass_a_guard.job);
                        pass_a_target_mi = mi;
                        pass_a_is_cold_fill = true;
                        pa_active_slot = -1;
                        return;
                    }
                }

                // Case B: Confirmed-active pre-wave into sp.nvme_stage[0] and sp.nvme_stage[1] (up to 48 experts
                // overlapped behind Pass A with zero wasted reads and zero Pass-A wait stalls).
                // On cold layers (`!b_ready`), skip launching a brand-new pre-wave in the final 2 sub-chunks
                // so `seed_lot` does not stall waiting for it to finish.
                if (!b_ready && pa_gpu_wi + 2 >= M) return;
                int target_slot = -1;
                for (int sl = 0; sl < 2; ++sl) {
                    if (!pa_pre_ids[size_t(sl)].empty() || pa_pre_done[size_t(sl)]) continue;
                    if (sp.nvme_h2d_pending[size_t(sl)] && sp.nvme_h2d_ev[size_t(sl)]) {
                        if (cudaEventQuery(sp.nvme_h2d_ev[size_t(sl)]) != cudaSuccess) continue;
                        sp.nvme_h2d_pending[size_t(sl)] = false;
                    }
                    target_slot = sl;
                    break;
                }
                if (target_slot < 0) return;
                auto pre_ids = pick_pa_top(sp.nvme_wave_cap);
                if (!pre_ids.empty()) {
                    for (int e : pre_ids) pa_queued[size_t(e)] = 1u;
                    if (prof_sw) sw_pass_a_nvme_exps += uint64_t(pre_ids.size());
                    bank->begin_host_tier_read_into(mi, pre_ids, sp.nvme_stage[size_t(target_slot)],
                                                    sp.nvme_slot_stride, /*admit_free=*/false, pass_a_guard.job);
                    pass_a_target_mi = mi;
                    pass_a_is_cold_fill = false;
                    pa_active_slot = target_slot;
                    pa_pre_ids[size_t(target_slot)] = std::move(pre_ids);
                }
            };

            auto sync_event_with_pass_a_poll = [&](cudaEvent_t ev) {
                const std::function<void()> fn =
                    (layer_pa_nvme && nvme_rank_turn) ? std::function<void()>([&]() { poll_pass_a_router_nvme(); })
                                                      : std::function<void()>{};
                sync_event_polling(ev, "waiting for super-window event", fn);
            };

            // On non-MoE dense/DSA layers during large cold prefills (W >= 4096), keep NVMe continuously
            // pre-filling upcoming cold MoE layers' free HostTier blocks across every sub-chunk and layer boundary.
            const bool dense_cold_fill_on = (!is_banked_moe && W >= 4096 && M >= 4 && can_pass_a_nvme &&
                                             host_tier != nullptr && bank != nullptr);
            auto poll_dense_cold_fill = [&](int cur_wi) {
                if (!dense_cold_fill_on || !nvme_rank_turn) return;
                const int wave_cap = (w.has_dense_ffn && cur_wi + 4 < M) ? std::max(sp.nvme_wave_cap, 48) : sp.nvme_wave_cap;
                launch_bg_cold_fill(blk + 1, wave_cap);
            };

            const auto t_pa0 = prof_sw ? SwClock::now() : SwClock::time_point{};
            float * const async_dev_s[2] = {streams_base, sp.streams_alt};
            sp.dev_h2d_pending = {false, false};
            sp.dev_d2h_pending = {false, false};
            auto async_stage_h2d = [&](int target_wi, const std::function<void()> & poll_fn) {
                const size_t slot = size_t(target_wi & 1);
                const int woff_t = subs[size_t(target_wi)].first;
                const int nw_t = subs[size_t(target_wi)].second;
                const size_t bytes = size_t(nw_t) * h_stride * sizeof(float);
                if (sp.h_host_reg) {
                    if (target_wi >= 2 && !need_full_h_d2h) {
                        nemochonk_check(cudaStreamWaitEvent(copy_s, sp.dev_comp_ev[slot].get(), 0),
                                        "waiting for prior Pass-A compute before direct async H2D");
                    }
                    nemochonk_check(cudaMemcpyAsync(async_dev_s[slot], sp.h_host + size_t(woff_t) * h_stride, bytes,
                                                    cudaMemcpyHostToDevice, copy_s),
                                    "direct async uploading super-window streams");
                    nemochonk_check(cudaEventRecord(sp.dev_h2d_ev[slot].get(), copy_s), "recording async Pass-A H2D ready");
                    sp.dev_h2d_pending[slot] = true;
                    return;
                }
                if (sp.h_in_pending[slot]) {
                    sync_event_polling(sp.h_in_ev[slot], "waiting for async Pass-A H2D stage", poll_fn);
                    sp.h_in_pending[slot] = false;
                }
                std::memcpy(sp.h_in_stage[slot], sp.h_host + size_t(woff_t) * h_stride, bytes);
                if (target_wi >= 2 && !need_full_h_d2h) {
                    nemochonk_check(cudaStreamWaitEvent(copy_s, sp.dev_comp_ev[slot].get(), 0),
                                    "waiting for prior Pass-A compute before async H2D");
                }
                nemochonk_check(cudaMemcpyAsync(async_dev_s[slot], sp.h_in_stage[slot], bytes,
                                                cudaMemcpyHostToDevice, copy_s),
                                "async uploading super-window streams");
                nemochonk_check(cudaEventRecord(sp.h_in_ev[slot], copy_s), "recording async Pass-A H2D host stage");
                nemochonk_check(cudaEventRecord(sp.dev_h2d_ev[slot].get(), copy_s), "recording async Pass-A H2D ready");
                sp.h_in_pending[slot] = true;
            };
            if (async_stream_io && blk > lo && M > 0) {
                async_stage_h2d(0, {});
            }
            // ---------------- Pass A: sub-chunked Mixer + Shortcut Router + Shared Expert ----------------
            for (int wi = 0; wi < M; ++wi) {
                if (wi > 0) poll_pass_a_router_nvme();
                poll_dense_cold_fill(wi);
                const std::function<void()> pa_poll =
                    (layer_pa_nvme && nvme_rank_turn)
                        ? std::function<void()>([&]() { poll_pass_a_router_nvme(); })
                        : ((dense_cold_fill_on && nvme_rank_turn)
                               ? std::function<void()>([&, wi]() { poll_dense_cold_fill(wi); })
                               : std::function<void()>{});
                const int woff = subs[size_t(wi)].first;
                const int nw = subs[size_t(wi)].second;
                const int sub_pos = wpos + woff;
                const size_t cur_slot = size_t(wi & 1);
                ScopedStreamSlice stream_slice(
                    streams_buf,
                    async_stream_io
                        ? async_dev_s[cur_slot]
                        : (in_vram_streams ? (streams_base + size_t(woff) * h_stride) : streams_base));

                if (blk == lo) {
                    if (async_stream_io && sp.dev_d2h_pending[cur_slot]) {
                        nemochonk_check(cudaStreamWaitEvent(s(), sp.dev_d2h_ev[cur_slot].get(), 0),
                                        "waiting for async Pass-A D2H before writing initial stream");
                        sp.dev_d2h_pending[cur_slot] = false;
                    }
                    if (lo == 0) {
                        if (wi > 0) {
                            sync_event_with_pass_a_poll(sp.embed_ev.get());
                        }
                        embedding.gather_f32(ids + woff, size_t(nw), pinned_embed);
                        if (!active_images.empty()) {
                            overlay_prompt_images(active_images, sub_pos, nw, pinned_embed);
                        }
                        nemochonk_check(cudaMemcpyAsync(x_buf, pinned_embed, size_t(nw) * size_t(H) * sizeof(float),
                                                        cudaMemcpyHostToDevice, s()),
                                        "uploading super-window token embeddings");
                        nemochonk_check(cudaEventRecord(sp.embed_ev.get(), s()),
                                        "recording super-window embed upload");
                        nemochonk_cuda::hc_init_streams(x_buf, streams_buf, S, H, nw, s());
                    } else {
                        relay_streams(/*send=*/false, nw);
                        if (wi == 0) {
                            synchronize_blocking("waiting for super-window peer relay");
                            nvme_rank_turn = true;
                        }
                    }
                } else {
                    if (async_stream_io) {
                        nemochonk_check(cudaStreamWaitEvent(s(), sp.dev_h2d_ev[cur_slot].get(), 0),
                                        "waiting for async Pass-A H2D ready");
                        if (wi + 1 < M) async_stage_h2d(wi + 1, pa_poll);
                    } else if (!in_vram_streams) {
                        upload_h_sub(woff, nw, wi, pa_poll);
                    }
                    if (pending_moe) apply_pending_moe(*pending_moe, woff, nw);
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
                } else {
                    // Pre-mixer Shortcut-MoE readout + router + latent_down across sub-chunk
                    const bool sc_h = w.moe_pre_fused.p
                                          ? mat_wants_half(w.moe_pre_fused, nw)
                                          : (mat_wants_half(w.router, nw) || mat_wants_half(w.latent_down, nw));
                    nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_moe_read, w.ffn_pre_exp_norm, shortcut_buf,
                                                    sc_h ? input_half : nullptr, H, cfg.rms_eps, nw, s());
                    const float * rl_p = route_logits;
                    const float * lat_p = lat_buf;
                    if (w.moe_pre_fused.p) {
                        project(w.moe_pre_fused, shortcut_buf, sc_h ? input_half : nullptr, moe_pre_out, nw);
                        if (nw == 1) {
                            rl_p = moe_pre_out;
                            lat_p = moe_pre_out + E;
                        } else {
                            nemochonk_cuda::split_2_f32(moe_pre_out, route_logits, E, lat_buf, L, nw, s());
                        }
                    } else {
                        const bool both_bf16 =
                            (w.router.type == GGML_BF16 && w.latent_down.type == GGML_BF16 &&
                             input_bf16 && size_t(nw) * size_t(H) <= input_half_elems);
                        project(w.router, shortcut_buf, sc_h ? input_half : nullptr, route_logits, nw);
                        project(w.latent_down, shortcut_buf, sc_h ? input_half : nullptr, lat_buf, nw,
                                true, false, /*reuse_bf16_x=*/both_bf16);
                    }
                    moe_common::route_sigmoid_topk(rl_p, w.router_bias, expert_ids, route_weights, E, K,
                                                   cfg.expert_weights_norm, cfg.routed_scale,
                                                   cfg.router_bias_on_logits, nw, s());
                    common::f32_to_half(lat_p, sp.whole_lat_h + size_t(woff) * size_t(L), nw * L, s());
                    nemochonk_check(cudaMemcpyAsync(sp.whole_weights + size_t(woff) * size_t(K), route_weights,
                                                    size_t(nw) * size_t(K) * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, s()),
                                    "staging super-window router weights");
                    nemochonk_check(cudaMemcpyAsync(sp.pinned_ids + size_t(woff) * size_t(K), expert_ids,
                                                    size_t(nw) * size_t(K) * sizeof(int),
                                                    cudaMemcpyDeviceToHost, s()),
                                    "reading super-window routed IDs");
                    if (sw_cpu_ready && cpu_lane_active(w.moe_idx)) {
                        nemochonk_check(cudaMemcpyAsync(sp.h_lat_h + size_t(woff) * size_t(L),
                                                        sp.whole_lat_h + size_t(woff) * size_t(L),
                                                        size_t(nw) * size_t(L) * sizeof(__half),
                                                        cudaMemcpyDeviceToHost, s()),
                                        "reading super-window latent inputs for CPU lane");
                    }
                    if (layer_pa_nvme && nvme_rank_turn && wi < int(sp.sub_done_ev.size())) {
                        nemochonk_check(cudaEventRecord(sp.sub_done_ev[size_t(wi)].get(), s()),
                                        "recording super-window sub-chunk route event");
                        pa_recorded_wi = wi + 1;
                    }
                    if (wi + 1 == M) {
                        nemochonk_check(cudaEventRecord(route_ev.get(), s()), "recording super-window route event");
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
                    poll_pass_a_router_nvme();
                }

                if (w.is_gdp) {
                    if (sys_rel > 0 && woff + nw == sys_rel) save_gdp_layer_snap(pc_sys, w.gdp_idx);
                    if (anchor_rel > 0 && woff + nw == anchor_rel) save_gdp_layer_snap(pc_anchor, w.gdp_idx);
                }

                if (async_stream_io) {
                    nemochonk_check(cudaEventRecord(sp.dev_comp_ev[cur_slot].get(), s()),
                                    "recording async Pass-A compute done");
                    if (need_full_h_d2h) {
                        const size_t bytes = size_t(nw) * h_stride * sizeof(float);
                        if (sp.h_host_reg) {
                            nemochonk_check(cudaStreamWaitEvent(copy_s, sp.dev_comp_ev[cur_slot].get(), 0),
                                            "waiting for Pass-A compute before direct async D2H");
                            nemochonk_check(cudaMemcpyAsync(sp.h_host + size_t(woff) * h_stride, async_dev_s[cur_slot],
                                                            bytes, cudaMemcpyDeviceToHost, copy_s),
                                            "direct async saving super-window streams");
                            nemochonk_check(cudaEventRecord(sp.dev_d2h_ev[cur_slot].get(), copy_s),
                                            "recording async Pass-A D2H device done");
                            sp.dev_d2h_pending[cur_slot] = true;
                        } else {
                            finish_h_out_slot(cur_slot, "waiting for async Pass-A D2H stage", pa_poll);
                            nemochonk_check(cudaStreamWaitEvent(copy_s, sp.dev_comp_ev[cur_slot].get(), 0),
                                            "waiting for Pass-A compute before async D2H");
                            nemochonk_check(cudaMemcpyAsync(sp.h_out_stage[cur_slot], async_dev_s[cur_slot], bytes,
                                                            cudaMemcpyDeviceToHost, copy_s),
                                            "async saving super-window streams");
                            nemochonk_check(cudaEventRecord(sp.h_out_ev[cur_slot], copy_s),
                                            "recording async Pass-A D2H host stage");
                            nemochonk_check(cudaEventRecord(sp.dev_d2h_ev[cur_slot].get(), copy_s),
                                            "recording async Pass-A D2H device done");
                            sp.h_out_woff[cur_slot] = woff;
                            sp.h_out_nw[cur_slot] = nw;
                            sp.h_out_pending[cur_slot] = true;
                            sp.dev_d2h_pending[cur_slot] = true;
                        }
                    } else if (do_sample && wi + 1 == M) {
                        save_h_sub(W - 1, 1, 0, nw - 1, pa_poll);
                    }
                } else if (need_full_h_d2h) {
                    save_h_sub(woff, nw, wi, 0, pa_poll);
                } else if (!in_vram_streams && do_sample && wi + 1 == M) {
                    save_h_sub(W - 1, 1, 0, nw - 1, pa_poll);
                }
            }

            if (is_banked_moe && !skip_final_moe) {
                sync_event_with_pass_a_poll(route_ev.get());
            }
            if (prof_sw) {
                sw_pass_a_ms += sw_ms(t_pa0, SwClock::now());
            }
            if (!is_banked_moe || skip_final_moe) {
                pending_moe = nullptr;
            } else {
                // ---------------- Pass B: Expert-Major Routed MoE across ALL W tokens ----------------
                const int mi = w.moe_idx;
                nemochonk_check(cudaMemsetAsync(sp.whole_lat_acc, 0, size_t(W) * size_t(L) * sizeof(float), s()),
                                "clearing super-window latent accumulator");
                if (shared_dq_scratch && sp.pass_a_done_ev && copy_s != s()) {
                    nemochonk_check(cudaEventRecord(sp.pass_a_done_ev.get(), s()),
                                    "recording Pass-A dequant_half completion");
                    nemochonk_check(cudaStreamWaitEvent(copy_s, sp.pass_a_done_ev.get(), 0),
                                    "ordering Pass-B scratch H2D after Pass-A dequant_half");
                }
                if (pass_a_guard.job.active && pass_a_is_cold_fill) {
                    finish_pass_a_job(/*record_wait=*/true);
                }

                const int total_asg = W * K;
                auto & buckets = buckets_pool;
                for (auto & b : buckets) b.clear();
                for (int a = 0; a < total_asg; ++a) {
                    const int e = sp.pinned_ids[a];
                    if (e >= 0 && e < E) buckets[size_t(e)].push_back(a);
                }

                    // Pre-allocate scratch vector reused across all waves in this MoE layer (avoids 300+ heap allocs).
                    struct Entry { int slot; int exp_id; size_t beg; size_t end; };
                    std::vector<Entry> lot_entries;
                    auto run_loaded_lot = [&](const Mat & u, const Mat & d,
                                              const std::vector<int> & lot_ids, const std::vector<int> & phys_slots,
                                              int slots_bank, const std::function<void()> & wait_before_first) {
                        if (lot_ids.empty() || slots_bank <= 0) return;
                    if (!u.fmt || !d.fmt)
                        throw std::runtime_error("nemochonk: super-window routed experts missing WeightFormat");
                    const int max_cap = std::max(1, int(sp.max_group_ints / size_t(slots_bank)));
                    const int single_step = std::min(sp.batch_cap, max_cap);
                    const bool mmq_buf_ok = sp.mq_act && sp.d_tiles &&
                                            tqllm_cuda::mmq_device_tiles_bound(sp.batch_cap, slots_bank, 8) <= sp.tiles_cap;
                    auto can_mmq = [&](const Mat & m, int cols) {
                        return mmq_buf_ok && tqllm_cuda::mmq_supports(m.fmt->expert_kernel_id(), cols) &&
                               tqllm_cuda::mmq_act_bytes(sp.batch_cap, cols) <= sp.mq_act_bytes;
                    };
                    const bool u_mmq = can_mmq(u, L);
                    const bool d_mmq = can_mmq(d, F);

                    bool first_slice = true;
                    auto exec_slice = [&](const std::vector<Entry> & entries, int a_batch, int cap) {
                        if (entries.empty() || a_batch <= 0 || cap <= 0) return;
                        const int buf = int(slice_seq++ & 3u);
                        if (sp.meta_pending[size_t(buf)]) {
                            nemochonk_check(cudaEventSynchronize(sp.meta_ev[size_t(buf)].get()),
                                            "waiting for prior super-window metadata buffer");
                            sp.meta_pending[size_t(buf)] = false;
                        }
                        const size_t group_ints = size_t(slots_bank) * size_t(cap);
                        int * h_counts = sp.h_meta[size_t(buf)];
                        int * h_groups = h_counts + slots_bank;
                        int * h_tok = h_groups + group_ints;
                        int * h_asg = h_tok + a_batch;
                        std::memset(h_counts, 0, size_t(slots_bank) * sizeof(int));

                        int a_local = 0;
                        for (const auto & en : entries) {
                            const auto & asgs = buckets[size_t(en.exp_id)];
                            h_counts[en.slot] = int(en.end - en.beg);
                            int * g_row = h_groups + size_t(en.slot) * size_t(cap);
                            for (size_t j = en.beg; j < en.end; ++j) {
                                const int a_glob = asgs[j];
                                g_row[j - en.beg] = a_local;
                                h_tok[a_local] = a_glob / K;
                                h_asg[a_local] = a_glob;
                                ++a_local;
                            }
                        }

                        // Upload tiny slice metadata on `s()` so `bank_miss_stream` stays dedicated to overlapping
                        // next-wave weight H2D DMAs without serializing `res_uniq` or ping-pong scratch waves.
                        nemochonk_check(cudaMemcpyAsync(sp.d_counts[size_t(buf)], h_counts,
                                                        size_t(slots_bank) * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()),
                                        "uploading super-window expert counts");
                        nemochonk_check(cudaMemcpyAsync(sp.d_groups[size_t(buf)], h_groups,
                                                        group_ints * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()),
                                        "uploading super-window expert groups");
                        nemochonk_check(cudaMemcpyAsync(sp.d_gather_tok[size_t(buf)], h_tok,
                                                        size_t(a_batch) * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()),
                                        "uploading super-window gather map");
                        int * h_sorted = sp.sorted_scatter_map(buf);
                        fill_sorted_scatter_map(h_asg, a_batch, sp.batch_cap, h_sorted);
                        nemochonk_check(cudaMemcpyAsync(sp.d_scatter_asg[size_t(buf)], h_sorted,
                                                        size_t(a_batch) * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()),
                                        "uploading super-window scatter map");
                        if (first_slice) {
                            if (wait_before_first) wait_before_first();
                            first_slice = false;
                        }
                        nemochonk_cuda::gather_rows_h(sp.whole_lat_h, sp.d_gather_tok[size_t(buf)],
                                                      sp.d_batch_xh, a_batch, L, s());
                        auto run_proj = [&](const Mat & m, int rows, int cols, const __half * xin,
                                            __nv_bfloat16 * yout, bool use_mmq, const char * tag) {
                            bool ok = false;
                            if (use_mmq) {
                                const int fid = m.fmt->expert_kernel_id();
                                tqllm_cuda::mmq_quantize_act(xin, a_batch, cols, sp.mq_act, s(),
                                                             tqllm_cuda::mmq_act_layout(fid));
                                ok = tqllm_cuda::mmq_expert_gemm(fid, static_cast<const uint8_t *>(m.p), m.aux,
                                                                 /*tiled=*/false, rows, cols,
                                                                 sp.d_counts[size_t(buf)], h_counts,
                                                                 sp.d_groups[size_t(buf)], cap, slots_bank, /*div=*/1,
                                                                 sp.mq_act, a_batch, yout, sp.d_tiles, sp.tiles_cap, s());
                            } else {
                                ok = m.fmt->expert_gemm_with_host_counts(m, xin, yout, rows,
                                                                         sp.d_counts[size_t(buf)], h_counts,
                                                                         sp.d_groups[size_t(buf)], cap, slots_bank, 1,
                                                                         /*per_slot_input=*/true, s());
                            }
                            if (!ok) {
                                throw std::runtime_error(std::string("nemochonk: super-window ") +
                                                         (use_mmq ? "MMQ " : "") + tag +
                                                         " GEMM refused " + m.fmt->name());
                            }
                        };
                        run_proj(u, F, L, sp.d_batch_xh, expert_up_b, u_mmq, "up");
                        nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h,
                                                                      a_batch * F, cfg.relu_clamp, s());
                        run_proj(d, L, F, expert_act_h, expert_down_b, d_mmq, "down");
                        // the gather map is consumed by now (same stream): reuse it for the sorted source rows
                        nemochonk_check(cudaMemcpyAsync(sp.d_gather_tok[size_t(buf)], h_sorted + sp.batch_cap,
                                                        size_t(a_batch) * sizeof(int), cudaMemcpyHostToDevice, s()),
                                        "uploading super-window sorted rows");
                        nemochonk_cuda::weighted_sorted_add_bf16_f32(expert_down_b, sp.d_scatter_asg[size_t(buf)],
                                                                     sp.d_gather_tok[size_t(buf)], sp.whole_weights,
                                                                     sp.whole_lat_acc, a_batch, L, K, s());
                        nemochonk_check(cudaEventRecord(sp.meta_ev[size_t(buf)].get(), s()),
                                        "recording super-window metadata done");
                        sp.meta_pending[size_t(buf)] = true;
                    };

                        lot_entries.clear();
                        lot_entries.reserve(lot_ids.size());
                        int cur_asg = 0, cur_cap = 0;
                        for (size_t i = 0; i < lot_ids.size(); ++i) {
                            const int e = lot_ids[i];
                            const int slot = phys_slots[i];
                            if (slot < 0 || slot >= slots_bank) continue;
                            const size_t sz = buckets[size_t(e)].size();
                            if (sz == 0) continue;
                            if (int(sz) > single_step) {
                                if (!lot_entries.empty()) {
                                    exec_slice(lot_entries, cur_asg, cur_cap);
                                    lot_entries.clear();
                                    cur_asg = cur_cap = 0;
                                }
                                for (size_t off = 0; off < sz; off += size_t(single_step)) {
                                    const size_t end = std::min(sz, off + size_t(single_step));
                                    const int cnt = int(end - off);
                                    exec_slice({{slot, e, off, end}}, cnt, cnt);
                                }
                                continue;
                            }
                            if (cur_asg + int(sz) > sp.batch_cap) {
                                exec_slice(lot_entries, cur_asg, cur_cap);
                                lot_entries.clear();
                                cur_asg = cur_cap = 0;
                            }
                            lot_entries.push_back({slot, e, 0, sz});
                            cur_asg += int(sz);
                            cur_cap = std::max(cur_cap, int(sz));
                        }
                        if (!lot_entries.empty()) exec_slice(lot_entries, cur_asg, cur_cap);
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
                    const int tail_start = std::max(0, W - 256) * K;
                    std::vector<int> tail_cnt(size_t(E), 0), total_cnt(size_t(E), 0);
                    for (int e = 0; e < E; ++e) {
                        total_cnt[size_t(e)] = int(buckets[size_t(e)].size());
                        for (int a : buckets[size_t(e)]) {
                            if (a >= tail_start) ++tail_cnt[size_t(e)];
                        }
                    }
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
                        return buckets[size_t(a)].size() > buckets[size_t(b)].size();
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
                        const auto seed_lot = pick_hot_cands(cold_uniq, size_t(std::min(bank_cap, 8)),
                                                             /*require_hot=*/false, /*inc_warm=*/false);
                        seed_lot_n = int(seed_lot.size());
                        for (int e : seed_lot) in_seed[size_t(e)] = 1u;
                        cold_uniq.erase(std::remove_if(cold_uniq.begin(), cold_uniq.end(),
                                                       [&](int e) { return in_seed[size_t(e)] != 0u; }),
                                        cold_uniq.end());
                        const auto seed_slots = bank->prepare_prefill_lot(mi, seed_lot, 0, /*protect_scan=*/false);
                        run_loaded_lot(bank->up(), bank->down(), seed_lot, seed_slots, bank_cap,
                                       [&]() { bank->wait_misses(); });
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
                            if (!warm_ram_lot.empty()) {
                                cold_uniq.erase(std::remove_if(cold_uniq.begin(), cold_uniq.end(),
                                                               [&](int e) { return in_warm[size_t(e)] != 0u; }),
                                                cold_uniq.end());
                            }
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
                            cold_uniq.erase(std::remove_if(cold_uniq.begin(), cold_uniq.end(),
                                                           [&](int e) { return in_hot[size_t(e)] != 0u; }),
                                            cold_uniq.end());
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

                    // Sort NVMe cold experts by ascending expert ID for sequential GGUF file offsets.
                    std::sort(lot_cold_ids.begin(), lot_cold_ids.end());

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
                    if (sw_cpu_ready && cpu_lane_active(mi) && !scr_cold_ids.empty() &&
                        size_t(mi) < moe_slot_bytes.size() && moe_slot_bytes[size_t(mi)] > 0) {
                        std::vector<uint8_t> res_mask(size_t(E), 0u), in_tier_mask(size_t(E), 0u);
                        for (int e : res_uniq) if (e >= 0 && e < E) res_mask[size_t(e)] = 1u;
                        for (int e = 0; e < E; ++e) if (in_seed[size_t(e)]) res_mask[size_t(e)] = 1u;
                        for (int e : scr_cold_ids) if (e >= 0 && e < E) in_tier_mask[size_t(e)] = 1u;
                        const bool nvme_active = !lot_cold_ids.empty();
                        size_t pre_loaded = 0;
                        if (nvme_active) {
                            for (int sl = 0; sl < 2; ++sl) {
                                if (pa_pre_done[size_t(sl)]) pre_loaded += pa_pre_ids[size_t(sl)].size();
                            }
                        }
                        const size_t rem_nvme = lot_cold_ids.size() > pre_loaded
                                                    ? (lot_cold_ids.size() - pre_loaded)
                                                    : 0u;
                        const bool heavy_nvme = rem_nvme >= 12u;
                        const int base_th = cpu_exec->threads();
                        const int cpu_pf_threads = heavy_nvme
                            ? ((base_th >= 4) ? std::max(2, base_th - 2) : base_th)
                            : base_th;
                        const double pcie_gbps = pcie_h2d_gbps > 0.0 ? pcie_h2d_gbps : 12.0;
                        const double gpu_eff_pcie = nvme_active ? pcie_gbps : (pcie_gbps * 0.78);
                        double nvme_gbps = 6.2;
                        {
                            const auto st = host_tier->stats();
                            const uint64_t disk_b = st.load_bytes + st.stream_read_bytes;
                            if (disk_b >= (uint64_t(256) << 20) && st.load_ms > 1.0)
                                nvme_gbps = std::clamp(double(disk_b) / (st.load_ms * 1.0e6), 1.0, 16.0);
                        }
                        if (nvme_active && pre_loaded > 0) {
                            const size_t rem = std::max<size_t>(1u, rem_nvme);
                            nvme_gbps = std::min(16.0, nvme_gbps * (double(lot_cold_ids.size()) / double(rem)));
                        }
                        HostTierCpuTiming adj_cost{};
                        const HostTierCpuTiming * cpu_cost = nullptr;
                        if (size_t(mi) < moe_cpu_cost.size() && moe_cpu_cost[size_t(mi)].valid()) {
                            adj_cost = moe_cpu_cost[size_t(mi)];
                            // Account for reduced thread cap + shared DDR4 bandwidth when ReadPool + PCIe DMA run concurrently.
                            const double cont_scale = heavy_nvme
                                ? ((double(base_th) / double(cpu_pf_threads)) * 1.30)
                                : (nvme_active ? (double(base_th) / double(cpu_pf_threads)) : 1.18);
                            adj_cost.pass_ms *= cont_scale;
                            adj_cost.tok_ms *= cont_scale;
                            cpu_cost = &adj_cost;
                        }
                        const int max_cpu_asgs = int(std::min<size_t>(sp.sw_cpu_cap, size_t(std::numeric_limits<int>::max())));
                        const std::vector<int> cpu_cand = host_tier_select_prefill_cpu_experts(
                            buckets, res_mask, in_tier_mask, moe_slot_bytes[size_t(mi)], cpu_pf_threads,
                            gpu_eff_pcie, nvme_gbps, /*max_tok_per_expert=*/32, max_cpu_asgs, cpu_cost,
                            /*exclude_mask=*/nullptr, host_ddr_gbps);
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
                                if (sp.cpu_out_pending && sp.cpu_out_ev) {
                                    nemochonk_check(cudaEventSynchronize(sp.cpu_out_ev),
                                                    "waiting for prior super-window CPU output upload");
                                    sp.cpu_out_pending = false;
                                }
                                if (prof_sw) sw_cpu_exps += uint64_t(cpu_cand.size());
                                cpu_wait_guard.exec = cpu_exec.get();
                                cpu_exec->start_async_f16(moe_cpu_desc[size_t(mi)],
                                                          reinterpret_cast<const uint16_t *>(sp.h_lat_h), W,
                                                          std::move(cpu_asgs), sp.h_cpu_out, cpu_pf_threads);
                            }
                        }
                    }

                    auto finish_cpu_offload = [&]() {
                        if (sw_cpu_out_asg.empty()) return;
                        const auto t_cw0 = prof_sw ? SwClock::now() : SwClock::time_point{};
                        (void)cpu_exec->wait_async();
                        if (prof_sw) sw_cpu_wait_ms += sw_ms(t_cw0, SwClock::now());
                        const int n_cpu = int(sw_cpu_out_asg.size());
                        std::memcpy(sp.h_cpu_asg, sw_cpu_out_asg.data(), size_t(n_cpu) * sizeof(int));
                        const int step = std::max(1, sp.batch_cap);
                        for (int off = 0; off < n_cpu; off += step) {
                            const int cnt = std::min(step, n_cpu - off);
                            const int buf = int(slice_seq++ & 3u);
                            if (sp.meta_pending[size_t(buf)]) {
                                nemochonk_check(cudaEventSynchronize(sp.meta_ev[size_t(buf)].get()),
                                                "waiting for prior super-window metadata buffer (CPU merge)");
                                sp.meta_pending[size_t(buf)] = false;
                            }
                            nemochonk_check(cudaMemcpyAsync(expert_down_b,
                                                            sp.h_cpu_out + size_t(off) * size_t(L),
                                                            size_t(cnt) * size_t(L) * sizeof(__nv_bfloat16),
                                                            cudaMemcpyHostToDevice, s()),
                                            "uploading super-window CPU-lane outputs");
                            int * h_sorted = sp.sorted_scatter_map(buf);
                            fill_sorted_scatter_map(sp.h_cpu_asg + off, cnt, sp.batch_cap, h_sorted);
                            nemochonk_check(cudaMemcpyAsync(sp.d_scatter_asg[size_t(buf)], h_sorted,
                                                            size_t(cnt) * sizeof(int),
                                                            cudaMemcpyHostToDevice, s()),
                                            "uploading super-window CPU-lane assignment map");
                            nemochonk_check(cudaMemcpyAsync(sp.d_gather_tok[size_t(buf)], h_sorted + sp.batch_cap,
                                                            size_t(cnt) * sizeof(int), cudaMemcpyHostToDevice, s()),
                                            "uploading super-window CPU-lane sorted rows");
                            nemochonk_cuda::weighted_sorted_add_bf16_f32(expert_down_b, sp.d_scatter_asg[size_t(buf)],
                                                                         sp.d_gather_tok[size_t(buf)], sp.whole_weights,
                                                                         sp.whole_lat_acc, cnt, L, K, s());
                            nemochonk_check(cudaEventRecord(sp.meta_ev[size_t(buf)].get(), s()),
                                            "recording super-window metadata done (CPU merge)");
                            sp.meta_pending[size_t(buf)] = true;
                        }
                        if (sp.cpu_out_ev) {
                            nemochonk_check(cudaEventRecord(sp.cpu_out_ev, s()),
                                            "recording super-window CPU output upload done");
                            sp.cpu_out_pending = true;
                        }
                        sw_cpu_out_asg.clear();
                    };

                    auto run_res_lot = [&]() {
                        if (res_uniq.empty()) return;
                        const auto t_r0 = prof_sw ? SwClock::now() : SwClock::time_point{};
                        const auto lot_slots = bank->prepare_prefill_lot(mi, res_uniq, 0, false);
                        run_loaded_lot(bank->up(), bank->down(), res_uniq, lot_slots, bank_cap,
                                       [&]() { bank->wait_misses(); });
                        if (prof_sw) sw_res_ms += sw_ms(t_r0, SwClock::now());
                    };

                    size_t warm_ram_off = 0;
                    auto run_warm_ram_step = [&](size_t max_n) {
                        if (warm_ram_off >= warm_ram_lot.size() || max_n == 0) return;
                        const auto t_w0 = prof_sw ? SwClock::now() : SwClock::time_point{};
                        const size_t cnt = std::min(max_n, warm_ram_lot.size() - warm_ram_off);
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

                    const size_t n_scr_waves = (scr_half > 0 && !scr_cold_ids.empty())
                        ? (scr_cold_ids.size() + size_t(scr_half) - 1u) / size_t(scr_half)
                        : 0u;

                    if (use_nvme_pipe && !lot_cold_ids.empty()) {
                        // 3-stage interleaved NVMe -> PCIe -> GPU pipeline with multi-sub-wave NVMe batches
                        // (up to 24 experts per ReadPool barrier) + optional Pass-A pre-waves.
                        if (prof_sw) {
                            sw_res_exps += uint64_t(res_uniq.size());
                            sw_ram_exps += uint64_t(scr_cold_ids.size());
                            sw_nvme_exps += uint64_t(lot_cold_ids.size());
                        }

                        // Adopt completed and/or in-flight Pass-A nvme_stage[0..1] pre-waves targeting this layer.
                        std::array<std::vector<size_t>, 2> pre_keep_pos;
                        std::array<std::vector<int>, 2> pre_keep_ids;
                        std::array<bool, 2> pre_wave_valid{false, false};
                        std::array<bool, 2> pre_wave_done{false, false};
                        {
                            std::vector<uint8_t> in_lot(size_t(E), 0u);
                            for (int e : lot_cold_ids) in_lot[size_t(e)] = 1u;
                            std::vector<uint8_t> in_pre_keep(size_t(E), 0u);
                            for (int sl = 0; sl < 2; ++sl) {
                                const bool is_inflight =
                                    pass_a_guard.job.active && !pass_a_is_cold_fill &&
                                    pass_a_target_mi == mi && pa_active_slot == sl;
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
                                    pre_wave_valid[size_t(sl)] = true;
                                    pre_wave_done[size_t(sl)] = pa_pre_done[size_t(sl)];
                                    if (is_inflight) {
                                        pass_a_target_mi = -1;
                                        pa_active_slot = -1;
                                    }
                                } else if (is_inflight) {
                                    finish_pass_a_job(/*record_wait=*/false);
                                }
                            }
                            if (pass_a_guard.job.active &&
                                (!pre_wave_valid[0] || pre_wave_done[0]) &&
                                (!pre_wave_valid[1] || pre_wave_done[1])) {
                                finish_pass_a_job(/*record_wait=*/false);
                            }
                            if (pre_wave_valid[0] || pre_wave_valid[1]) {
                                lot_cold_ids.erase(
                                    std::remove_if(lot_cold_ids.begin(), lot_cold_ids.end(),
                                                   [&](int e) { return in_pre_keep[size_t(e)] != 0u; }),
                                    lot_cold_ids.end());
                            }
                        }

                        std::vector<uint8_t> admit_mask(size_t(E), HostExpertTier::kAdmitInactive);
                        int cold_evict_budget = 0;
                        if (host_tier->frequency_admission() && !lot_cold_ids.empty()) {
                            for (int e = 0; e < E; ++e) {
                                if (!buckets[size_t(e)].empty()) admit_mask[size_t(e)] = HostExpertTier::kAdmitProtected;
                            }
                            const int layer_share = std::max(1, host_tier->layer_blocks_share(mi));
                            const size_t max_ev = std::clamp<size_t>(size_t(layer_share / 8), 4u, 16u);
                            const auto ev_ids = pick_hot_cands(lot_cold_ids, max_ev,
                                                               /*require_hot=*/true, /*inc_warm=*/incremental_warm);
                            for (int e : ev_ids) admit_mask[size_t(e)] = HostExpertTier::kAdmitHotEvict;
                            cold_evict_budget = int(ev_ids.size());
                        }

                        const size_t nvme_batch = size_t(std::max(scr_half, sp.nvme_wave_cap));
                        struct NvmeWaveSpec {
                            size_t beg = 0;
                            size_t cnt = 0;
                            int slot = 0;
                            bool is_pre = false;
                            bool pre_done = false;
                        };
                        std::vector<NvmeWaveSpec> nvme_waves;
                        nvme_waves.reserve((lot_cold_ids.size() + nvme_batch - 1u) / nvme_batch + 2u);
                        // Order completed pre-waves first, then any in-flight pre-wave, then remaining NVMe waves.
                        for (int sl = 0; sl < 2; ++sl) {
                            if (pre_wave_valid[size_t(sl)] && pre_wave_done[size_t(sl)]) {
                                nvme_waves.push_back({0u, pre_keep_ids[size_t(sl)].size(), sl, true, true});
                            }
                        }
                        for (int sl = 0; sl < 2; ++sl) {
                            if (pre_wave_valid[size_t(sl)] && !pre_wave_done[size_t(sl)]) {
                                nvme_waves.push_back({0u, pre_keep_ids[size_t(sl)].size(), sl, true, false});
                            }
                        }
                        int next_slot = nvme_waves.empty() ? 0 : (nvme_waves.back().slot ^ 1);
                        for (size_t off = 0; off < lot_cold_ids.size(); off += nvme_batch) {
                            nvme_waves.push_back({off, std::min(nvme_batch, lot_cold_ids.size() - off),
                                                  next_slot, false, false});
                            next_slot ^= 1;
                        }
                        const size_t n_nvme_waves = nvme_waves.size();
                        cudaStream_t h2d_stream = bank_miss_stream ? bank_miss_stream : s();

                        auto launch_nvme_wave = [&](size_t nwi) {
                            const auto & ws = nvme_waves[nwi];
                            const int slot = ws.slot;
                            if (sp.nvme_h2d_pending[size_t(slot)] && sp.nvme_h2d_ev[size_t(slot)]) {
                                nemochonk_check(cudaEventSynchronize(sp.nvme_h2d_ev[size_t(slot)]),
                                                "waiting for prior NVMe staging H2D");
                                sp.nvme_h2d_pending[size_t(slot)] = false;
                            }
                            std::vector<int> we(lot_cold_ids.begin() + ptrdiff_t(ws.beg),
                                                lot_cold_ids.begin() + ptrdiff_t(ws.beg + ws.cnt));
                            bank->begin_host_tier_read_into(mi, we, sp.nvme_stage[size_t(slot)],
                                                            sp.nvme_slot_stride, /*admit_free=*/true, pass_a_guard.job,
                                                            &cold_evict_budget, &admit_mask);
                        };

                        // Start first non-pre NVMe wave immediately if ReadPool is idle and its slot is free!
                        size_t launched_upto = 0;
                        while (launched_upto < n_nvme_waves && nvme_waves[launched_upto].is_pre) ++launched_upto;
                        if (!pass_a_guard.job.active && launched_upto < n_nvme_waves) {
                            const int sl = nvme_waves[launched_upto].slot;
                            const bool sl_occupied = pre_wave_valid[size_t(sl)];
                            if (!sl_occupied) {
                                launch_nvme_wave(launched_upto);
                                ++launched_upto;
                            }
                        }

                        run_res_lot();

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

                        struct StagedWave {
                            MixedExpertCache::TransientScratchBatch batch{};
                            std::vector<int> ids;
                            std::vector<int> slots;
                            bool is_nvme = false;
                        };
                        size_t scr_wi = 0, nvme_wi = 0;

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
                                nemochonk_check(cudaEventRecord(sp.nvme_h2d_ev[size_t(done_slot)], h2d_stream),
                                                "recording NVMe staging H2D event");
                                sp.nvme_h2d_pending[size_t(done_slot)] = true;
                                ready_nvme.slot = -1;
                                ready_nvme.ids.clear();
                                ready_nvme.ptrs.clear();
                                ready_nvme.row_major.clear();
                                ready_nvme.next_off = 0;
                            }
                            out.is_nvme = true;
                            out.slots.resize(cnt);
                            for (size_t i = 0; i < cnt; ++i) out.slots[i] = out.batch.slot_base + int(i);
                        };

                        auto stage_next_wave = [&](int grp, StagedWave & out) -> bool {
                            if (ready_nvme.active()) {
                                drain_ready_nvme_slice(grp, out);
                                return true;
                            }
                            maybe_launch_next_nvme();
                            if (scr_wi >= n_scr_waves && nvme_wi >= n_nvme_waves) return false;
                            const bool cur_nvme_ready =
                                (nvme_wi < n_nvme_waves) &&
                                ((nvme_waves[nvme_wi].is_pre && nvme_waves[nvme_wi].pre_done) ||
                                 (pass_a_guard.job.active && bank->host_tier_read_into_done(pass_a_guard.job)));
                            const bool take_nvme = (nvme_wi < n_nvme_waves) &&
                                                   (scr_wi >= n_scr_waves || cur_nvme_ready);
                            if (take_nvme) {
                                const size_t cur_nwi = nvme_wi++;
                                const auto & ws = nvme_waves[cur_nwi];
                                const int slot = ws.slot;

                                ready_nvme.slot = slot;
                                ready_nvme.next_off = 0;
                                if (ws.is_pre && ws.pre_done) {
                                    adopt_pre_wave(slot, pa_pre_ptrs[size_t(slot)], pa_pre_rm[size_t(slot)]);
                                } else {
                                    if (!ws.is_pre && cur_nwi >= launched_upto) {
                                        launch_nvme_wave(cur_nwi);
                                        launched_upto = cur_nwi + 1;
                                    }
                                    const auto t_nw0 = prof_sw ? SwClock::now() : SwClock::time_point{};
                                    bank->finish_host_tier_read_into(pass_a_guard.job);
                                    if (prof_sw) sw_nvme_wait_ms += sw_ms(t_nw0, SwClock::now());

                                    ready_nvme.pin_guard.cache = bank.get();
                                    ready_nvme.pin_guard.layer = mi;
                                    ready_nvme.pin_guard.ext_blocks = std::move(pass_a_guard.job.ext_blocks);
                                    if (ws.is_pre) {
                                        adopt_pre_wave(slot, pass_a_guard.job.ptrs, pass_a_guard.job.ptr_row_major);
                                    } else {
                                        ready_nvme.ids.assign(lot_cold_ids.begin() + ptrdiff_t(ws.beg),
                                                              lot_cold_ids.begin() + ptrdiff_t(ws.beg + ws.cnt));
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
                            const size_t cur_swi = scr_wi++;
                            const size_t beg = cur_swi * size_t(scr_half);
                            const size_t cnt = std::min(size_t(scr_half), scr_cold_ids.size() - beg);
                            out.ids.assign(scr_cold_ids.begin() + ptrdiff_t(beg),
                                           scr_cold_ids.begin() + ptrdiff_t(beg + cnt));
                            std::vector<const char *> wp(scr_cold_ptrs.begin() + ptrdiff_t(beg),
                                                         scr_cold_ptrs.begin() + ptrdiff_t(beg + cnt));
                            out.batch = bank->stage_transient_scratch(mi, out.ids, wp, grp);
                            out.is_nvme = false;
                            out.slots.resize(cnt);
                            for (size_t i = 0; i < cnt; ++i) out.slots[i] = out.batch.slot_base + int(i);
                            return true;
                        };

                        StagedWave cur{};
                        bool have_cur = stage_next_wave(0, cur);
                        while (have_cur) {
                            StagedWave next{};
                            const bool have_next = stage_next_wave(cur.batch.group ^ 1, next);
                            const auto t_g0 = prof_sw ? SwClock::now() : SwClock::time_point{};
                            run_loaded_lot(cur.batch.up, cur.batch.down, cur.ids, cur.slots, scr_slots,
                                           [&]() { bank->wait_transient_scratch(cur.batch.group); });
                            bank->release_transient_scratch(cur.batch.group);
                            if (prof_sw) {
                                const double dt = sw_ms(t_g0, SwClock::now());
                                if (cur.is_nvme) sw_nvme_gpu_ms += dt;
                                else sw_ram_gpu_ms += dt;
                            }
                            // Interleave RAM-resident VRAM bank warmup chunks behind in-flight NVMe reads (0 NVMe stall).
                            if (warm_ram_off < warm_ram_lot.size() && pass_a_guard.job.active &&
                                !bank->host_tier_read_into_done(pass_a_guard.job)) {
                                run_warm_ram_step(16u);
                            }
                            cur = std::move(next);
                            have_cur = have_next;
                        }
                        finish_cpu_offload();
                        pin_guard.unpin_now();
                        run_warm_ram_lot();
                        if (hot_lot.empty()) launch_bg_cold_fill(blk + 1, sp.nvme_wave_cap);
                    } else {
                        if (pass_a_guard.job.active) finish_pass_a_job(/*record_wait=*/false);
                        if (prof_sw) {
                            sw_res_exps += uint64_t(res_uniq.size());
                            sw_ram_exps += uint64_t(scr_cold_ids.size());
                            sw_nvme_exps += uint64_t(lot_cold_ids.size());
                        }
                        std::vector<int> scr_we;
                        std::vector<const char *> scr_wp;
                        scr_we.reserve(size_t(scr_half));
                        scr_wp.reserve(size_t(scr_half));
                        auto stage_scr_wave = [&](size_t wi, int grp) -> MixedExpertCache::TransientScratchBatch {
                            const size_t beg = wi * size_t(scr_half);
                            const size_t cnt = std::min(size_t(scr_half), scr_cold_ids.size() - beg);
                            scr_we.assign(scr_cold_ids.begin() + ptrdiff_t(beg),
                                          scr_cold_ids.begin() + ptrdiff_t(beg + cnt));
                            scr_wp.assign(scr_cold_ptrs.begin() + ptrdiff_t(beg),
                                          scr_cold_ptrs.begin() + ptrdiff_t(beg + cnt));
                            return bank->stage_transient_scratch(mi, scr_we, scr_wp, grp);
                        };

                        MixedExpertCache::TransientScratchBatch cur_scr{};
                        if (n_scr_waves > 0) cur_scr = stage_scr_wave(0, 0);

                        run_res_lot();
                        run_warm_ram_lot();
                        if (n_scr_waves > 0) {
                            std::vector<int> wave_ids, wave_slots;
                            wave_ids.reserve(size_t(scr_half));
                            wave_slots.reserve(size_t(scr_half));
                            for (size_t wi = 0; wi < n_scr_waves; ++wi) {
                                const int grp = int(wi & 1u);
                                MixedExpertCache::TransientScratchBatch next_scr{};
                                if (wi + 1u < n_scr_waves) next_scr = stage_scr_wave(wi + 1u, int((wi + 1u) & 1u));
                                const size_t beg = wi * size_t(scr_half);
                                const size_t cnt = std::min(size_t(scr_half), scr_cold_ids.size() - beg);
                                wave_ids.assign(scr_cold_ids.begin() + ptrdiff_t(beg),
                                                scr_cold_ids.begin() + ptrdiff_t(beg + cnt));
                                wave_slots.resize(cnt);
                                for (size_t i = 0; i < cnt; ++i) wave_slots[i] = cur_scr.slot_base + int(i);
                                const auto t_g0 = prof_sw ? SwClock::now() : SwClock::time_point{};
                                run_loaded_lot(cur_scr.up, cur_scr.down, wave_ids, wave_slots, scr_slots,
                                               [&]() { bank->wait_transient_scratch(grp); });
                                bank->release_transient_scratch(grp);
                                if (prof_sw) sw_ram_gpu_ms += sw_ms(t_g0, SwClock::now());
                                if (wi + 1u < n_scr_waves) cur_scr = next_scr;
                            }
                        }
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
                        for (size_t off = 0; off < lot_cold_ids.size(); off += size_t(eff_lot)) {
                            const size_t cnt = std::min(size_t(eff_lot), lot_cold_ids.size() - off);
                            std::vector<int> batch(lot_cold_ids.begin() + ptrdiff_t(off),
                                                   lot_cold_ids.begin() + ptrdiff_t(off + cnt));
                            const auto lot_slots = bank->prepare_prefill_lot(mi, batch, 0, protect_scan);
                            run_loaded_lot(bank->up(), bank->down(), batch, lot_slots, bank_cap,
                                           [&]() { bank->wait_misses(); });
                        }
                    }

                    // Shared non-scan VRAM warmup epilogue for hot_lot (runs even when lot_cold_ids was empty).
                    if (!hot_lot.empty()) {
                        const auto lot_slots = bank->prepare_prefill_lot(mi, hot_lot, 0, /*protect_scan=*/false);
                        run_loaded_lot(bank->up(), bank->down(), hot_lot, lot_slots, bank_cap,
                                       [&]() { bank->wait_misses(); });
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

        // ---------------- Finalize: Peer Relay Send OR Final Logits + MTP KV-Only Ingest ----------------
        const auto t_fin0 = prof_sw ? SwClock::now() : SwClock::time_point{};
        if (!in_vram_streams) flush_h_out();
        if (hi < cfg.n_layer) {
            for (int wi = 0; wi < M; ++wi) {
                const int woff = subs[size_t(wi)].first;
                const int nw = subs[size_t(wi)].second;
                ScopedStreamSlice stream_slice(
                    streams_buf, in_vram_streams ? (streams_base + size_t(woff) * h_stride) : streams_base);
                if (!in_vram_streams) upload_h_sub(woff, nw, wi);
                if (pending_moe) apply_pending_moe(*pending_moe, woff, nw);
                relay_streams(/*send=*/true, nw);
                if (wi + 1 < M) synchronize_blocking("waiting for super-window peer relay send");
            }
        }

        uint32_t next = 0;
        if (hi == cfg.n_layer) {
            if (mtp.loaded && ingest_mtp) {
                for (int wi = 0; wi < M; ++wi) {
                    const int woff = subs[size_t(wi)].first;
                    const int nw = subs[size_t(wi)].second;
                    ScopedStreamSlice stream_slice(
                        streams_buf, in_vram_streams ? (streams_base + size_t(woff) * h_stride) : streams_base);
                    if (!in_vram_streams) upload_h_sub(woff, nw, wi);
                    if (pending_moe) apply_pending_moe(*pending_moe, woff, nw);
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
                }
            } else if (do_sample) {
                float * last_stream = in_vram_streams ? (streams_base + size_t(W - 1) * h_stride) : streams_base;
                if (!in_vram_streams) upload_h_sub(W - 1, 1, 0);
                if (pending_moe) apply_pending_moe(*pending_moe, W - 1, 1, last_stream);
                const bool head_h = mat_wants_half(head, 1);
                nemochonk_cuda::hc_read_rmsnorm(last_stream, hc_head_read, output_norm, x_buf,
                                                head_h ? input_half : nullptr, H, cfg.rms_eps, 1, s());
                project_head_rows(x_buf, head_h ? input_half : nullptr, scores, 1);
            }
        }

        if (do_sample) {
            sample_tokens(1, uint32_t(wpos + W), nullptr, &next, need_logits_on_rank0, client, /*is_prefill=*/true);
            if (hi < cfg.n_layer) synchronize();
        } else {
            synchronize();
        }
        if (prof_sw) {
            sw_fin_ms = sw_ms(t_fin0, SwClock::now());
            const double tot_ms = sw_ms(t_sw_start, SwClock::now());
            std::fprintf(stderr,
                         "nemochonk[sw_prof]: blocks %d..%d W=%d in_vram=%d wave=%d tot=%.0fms | "
                         "alloc=%.0fms pass_a=%.0fms pa_wait=%.0fms res=%.0fms ram_gpu=%.0fms cpu_wait=%.0fms nvme_wait=%.0fms nvme_gpu=%.0fms fin=%.0fms | "
                         "exps res=%llu ram=%llu cpu=%llu nvme=%llu pa_nvme=%llu\n",
                         lo, hi - 1, W, in_vram_streams ? 1 : 0, sp.nvme_wave_cap, tot_ms,
                         sw_alloc_ms, sw_pass_a_ms, sw_pass_a_wait_ms, sw_res_ms, sw_ram_gpu_ms, sw_cpu_wait_ms,
                         sw_nvme_wait_ms, sw_nvme_gpu_ms, sw_fin_ms,
                         static_cast<unsigned long long>(sw_res_exps),
                         static_cast<unsigned long long>(sw_ram_exps),
                         static_cast<unsigned long long>(sw_cpu_exps),
                         static_cast<unsigned long long>(sw_nvme_exps),
                         static_cast<unsigned long long>(sw_pass_a_nvme_exps));
        }
        if (tp && !tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
        const bool snap_mtp_ok = mtp_enabled && spec_draft_limit > 0 && (!mtp.loaded || ingest_mtp);
        if (sys_rel > 0) {
            pc_sys.pos = uint32_t(sys_target);
            pc_sys.mtp_valid = snap_mtp_ok;
        }
        if (anchor_rel > 0) {
            pc_anchor.pos = uint32_t(anchor_target);
            pc_anchor.mtp_valid = snap_mtp_ok;
        }
        position = uint32_t(wpos + W);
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
