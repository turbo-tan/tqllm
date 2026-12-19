// Layer-outer super-window prefill for NemoChonk (reduces NVMe/PCIe cold-expert reloads by up to 32x).
#include "nemochonk_cuda_impl.hpp"

#include "common_kernels.cuh"
#include "device_caps.hpp"
#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "expert_bank_plan.hpp"
#include "expert_heat_policy.hpp"
#include "moe_common.cuh"
#include "nemochonk_kernels.cuh"
#include "prefill_observer.hpp"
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

struct SuperExtPinGuard {
    MixedExpertCache * cache = nullptr;
    int layer = -1;
    std::vector<int> ext_blocks;
    ~SuperExtPinGuard() {
        if (cache && !ext_blocks.empty()) {
            try { cache->unpin_host_tier_ext(layer, ext_blocks); } catch (...) {}
        }
    }
    void unpin_now() {
        if (cache && !ext_blocks.empty()) {
            cache->unpin_host_tier_ext(layer, ext_blocks);
            ext_blocks.clear();
        }
    }
};

struct SuperReadIntoGuard {
    MixedExpertCache * cache = nullptr;
    HostExpertTier::ReadIntoJob job;
    ~SuperReadIntoGuard() noexcept {
        if (cache && job.active) cache->abort_host_tier_read_into(job);
    }
};

struct NemoChonkSuperWork {
    struct EventFree { void operator()(cudaEvent_t e) const { cudaEventDestroy(e); } };
    using EventPtr = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventFree>;

    int W = 0;
    int batch_cap = 0;
    size_t max_group_ints = 0;

    float * h_host = nullptr;              // pageable [W, hc_mult, hidden]
    std::array<NemoChonkHostAlloc, 2> h_in_stage_mem, h_out_stage_mem;
    std::array<float *, 2> h_in_stage{nullptr, nullptr};
    std::array<float *, 2> h_out_stage{nullptr, nullptr};
    std::array<EventPtr, 2> h_in_ev, h_out_ev;
    std::array<bool, 2> h_in_pending{false, false};
    std::array<bool, 2> h_out_pending{false, false};
    std::array<int, 2> h_out_woff{0, 0};
    std::array<int, 2> h_out_nw{0, 0};
    bool h_stage_ready = false;
    NemoChonkHostAlloc pinned_ids_mem;     // pinned [W, K]
    int * pinned_ids = nullptr;
    std::array<NemoChonkHostAlloc, 2> h_meta_mem;
    std::array<int *, 2> h_meta{nullptr, nullptr};

    NemoChonkAlloc whole_lat_h_mem;        // device [W, L] FP16
    NemoChonkAlloc whole_lat_acc_mem;      // device [W, L] FP32
    NemoChonkAlloc whole_weights_mem;      // device [W, K] FP32
    NemoChonkAlloc d_batch_xh_mem;         // device [batch_cap, L] FP16
    NemoChonkAlloc d_eye3_mem;             // device [9] FP32 identity 3x3
    std::array<NemoChonkAlloc, 2> d_counts_mem, d_groups_mem, d_gather_tok_mem, d_scatter_asg_mem;

    __half * whole_lat_h = nullptr;
    float * whole_lat_acc = nullptr;
    float * whole_weights = nullptr;
    __half * d_batch_xh = nullptr;
    float * d_eye3 = nullptr;
    std::array<int *, 2> d_counts{nullptr, nullptr};
    std::array<int *, 2> d_groups{nullptr, nullptr};
    std::array<int *, 2> d_gather_tok{nullptr, nullptr};
    std::array<int *, 2> d_scatter_asg{nullptr, nullptr};

    std::array<EventPtr, 2> meta_ev;
    std::array<bool, 2> meta_pending{false, false};
    EventPtr embed_ev;

    // Double-buffered pinned host staging ring for 3-stage async NVMe -> PCIe -> GPU super-window waves.
    std::array<NemoChonkHostAlloc, 2> nvme_stage_mem;
    std::array<char *, 2> nvme_stage{nullptr, nullptr};
    std::array<EventPtr, 2> nvme_h2d_ev;
    std::array<bool, 2> nvme_h2d_pending{false, false};
    size_t nvme_slot_stride = 0;
    int nvme_wave_cap = 0;
    bool nvme_stage_ready = false;

    ~NemoChonkSuperWork() noexcept {
        for (int b = 0; b < 2; ++b) {
            if (nvme_h2d_pending[size_t(b)] && nvme_h2d_ev[size_t(b)])
                (void)cudaEventSynchronize(nvme_h2d_ev[size_t(b)].get());
            if (h_in_pending[size_t(b)] && h_in_ev[size_t(b)])
                (void)cudaEventSynchronize(h_in_ev[size_t(b)].get());
            if (h_out_pending[size_t(b)] && h_out_ev[size_t(b)])
                (void)cudaEventSynchronize(h_out_ev[size_t(b)].get());
            if (meta_pending[size_t(b)] && meta_ev[size_t(b)])
                (void)cudaEventSynchronize(meta_ev[size_t(b)].get());
        }
        if (h_host) std::free(h_host);
    }

    void allocate(int tokens, int chunk, int H, int S, int L, int E, int K, cudaStream_t stream,
                  int nvme_wave_slots = 0, size_t max_expert_slot_bytes = 0,
                  bool in_vram_streams = false) {
        W = tokens;
        const int eff_chunk = std::min(chunk, W);
        batch_cap = eff_chunk * K;
        max_group_ints = size_t(E) * size_t(eff_chunk);

        auto dev_alloc = [](NemoChonkAlloc & owner, size_t bytes, const char * what) -> void * {
            void * p = nullptr;
            nemochonk_check(cudaMalloc(&p, bytes), what);
            owner.reset(p);
            return p;
        };
        auto host_alloc = [](NemoChonkHostAlloc & owner, size_t bytes, const char * what) -> void * {
            void * p = nullptr;
            nemochonk_check(cudaMallocHost(&p, bytes), what);
            owner.reset(p);
            return p;
        };

        if (!in_vram_streams) {
            const size_t h_bytes = size_t(W) * size_t(S) * size_t(H) * sizeof(float);
            h_host = static_cast<float *>(std::malloc(h_bytes));
            if (!h_host) throw std::bad_alloc();

            // Double-buffered pinned H2D/D2H staging ring (4 * eff_chunk * S * H * 4 B, ~132 MiB on Flash):
            // upgrades pageable sp.h_host traffic from ~7-8 GB/s synchronous bounce to 13.4 GB/s async pinned DMA.
            const size_t stage_bytes = size_t(eff_chunk) * size_t(S) * size_t(H) * sizeof(float);
            bool stage_ok = true;
            for (int b = 0; b < 2 && stage_ok; ++b) {
                void * pin_in = nullptr;
                void * pin_out = nullptr;
                if (cudaMallocHost(&pin_in, stage_bytes) != cudaSuccess) {
                    (void)cudaGetLastError();
                    stage_ok = false;
                    break;
                }
                h_in_stage_mem[size_t(b)].reset(pin_in);
                h_in_stage[size_t(b)] = static_cast<float *>(pin_in);
                if (cudaMallocHost(&pin_out, stage_bytes) != cudaSuccess) {
                    (void)cudaGetLastError();
                    stage_ok = false;
                    break;
                }
                h_out_stage_mem[size_t(b)].reset(pin_out);
                h_out_stage[size_t(b)] = static_cast<float *>(pin_out);
                cudaEvent_t iev = nullptr, oev = nullptr;
                if (cudaEventCreateWithFlags(&iev, cudaEventBlockingSync | cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&oev, cudaEventBlockingSync | cudaEventDisableTiming) != cudaSuccess) {
                    (void)cudaGetLastError();
                    if (iev) cudaEventDestroy(iev);
                    if (oev) cudaEventDestroy(oev);
                    stage_ok = false;
                    break;
                }
                h_in_ev[size_t(b)].reset(iev);
                h_out_ev[size_t(b)].reset(oev);
            }
            if (stage_ok) {
                h_stage_ready = true;
            } else {
                for (int b = 0; b < 2; ++b) {
                    h_in_ev[size_t(b)].reset();
                    h_out_ev[size_t(b)].reset();
                    h_in_stage_mem[size_t(b)].reset();
                    h_out_stage_mem[size_t(b)].reset();
                    h_in_stage[size_t(b)] = nullptr;
                    h_out_stage[size_t(b)] = nullptr;
                }
            }
        }

        pinned_ids = static_cast<int *>(host_alloc(pinned_ids_mem, size_t(W) * size_t(K) * sizeof(int),
                                                   "allocating super-window pinned routed IDs"));

        whole_lat_h = static_cast<__half *>(dev_alloc(whole_lat_h_mem, size_t(W) * size_t(L) * sizeof(__half),
                                                      "allocating super-window latent inputs"));
        whole_lat_acc = static_cast<float *>(dev_alloc(whole_lat_acc_mem, size_t(W) * size_t(L) * sizeof(float),
                                                       "allocating super-window latent accumulator"));
        whole_weights = static_cast<float *>(dev_alloc(whole_weights_mem, size_t(W) * size_t(K) * sizeof(float),
                                                       "allocating super-window router weights"));
        d_batch_xh = static_cast<__half *>(dev_alloc(d_batch_xh_mem, size_t(batch_cap) * size_t(L) * sizeof(__half),
                                                     "allocating super-window gathered latent batch"));
        d_eye3 = static_cast<float *>(dev_alloc(d_eye3_mem, 9u * sizeof(float),
                                                "allocating super-window identity mix"));
        static constexpr float kEye3[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        nemochonk_check(cudaMemcpyAsync(d_eye3, kEye3, sizeof(kEye3), cudaMemcpyHostToDevice, stream),
                        "uploading super-window identity mix");

        const size_t meta_ints = size_t(E) + max_group_ints + 2u * size_t(batch_cap);
        for (int b = 0; b < 2; ++b) {
            h_meta[size_t(b)] = static_cast<int *>(host_alloc(h_meta_mem[size_t(b)], meta_ints * sizeof(int),
                                                              "allocating super-window pinned metadata"));
            d_counts[size_t(b)] = static_cast<int *>(dev_alloc(d_counts_mem[size_t(b)], size_t(E) * sizeof(int),
                                                               "allocating super-window counts"));
            d_groups[size_t(b)] = static_cast<int *>(dev_alloc(d_groups_mem[size_t(b)], max_group_ints * sizeof(int),
                                                               "allocating super-window groups"));
            d_gather_tok[size_t(b)] = static_cast<int *>(dev_alloc(d_gather_tok_mem[size_t(b)],
                                                                   size_t(batch_cap) * sizeof(int),
                                                                   "allocating super-window gather map"));
            d_scatter_asg[size_t(b)] = static_cast<int *>(dev_alloc(d_scatter_asg_mem[size_t(b)],
                                                                    size_t(batch_cap) * sizeof(int),
                                                                    "allocating super-window scatter map"));
            cudaEvent_t ev = nullptr;
            nemochonk_check(cudaEventCreateWithFlags(&ev, cudaEventBlockingSync | cudaEventDisableTiming),
                            "creating super-window metadata event");
            meta_ev[size_t(b)].reset(ev);
        }
        cudaEvent_t eev = nullptr;
        nemochonk_check(cudaEventCreateWithFlags(&eev, cudaEventBlockingSync | cudaEventDisableTiming),
                        "creating super-window embed event");
        embed_ev.reset(eev);

        if (nvme_wave_slots > 0 && max_expert_slot_bytes > 0) {
            const size_t stride = (max_expert_slot_bytes + 4095u) & ~size_t(4095u);
            const size_t buf_b = size_t(nvme_wave_slots) * stride;
            bool nvme_ok = true;
            for (int b = 0; b < 2 && nvme_ok; ++b) {
                void * p = nullptr;
                if (cudaMallocHost(&p, buf_b) != cudaSuccess) {
                    (void)cudaGetLastError();
                    nvme_ok = false;
                    break;
                }
                nvme_stage_mem[size_t(b)].reset(p);
                nvme_stage[size_t(b)] = static_cast<char *>(p);
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventBlockingSync | cudaEventDisableTiming) != cudaSuccess) {
                    (void)cudaGetLastError();
                    nvme_ok = false;
                    break;
                }
                nvme_h2d_ev[size_t(b)].reset(ev);
            }
            if (nvme_ok) {
                nvme_slot_stride = stride;
                nvme_wave_cap = nvme_wave_slots;
                nvme_stage_ready = true;
            } else {
                for (int b = 0; b < 2; ++b) {
                    nvme_h2d_ev[size_t(b)].reset();
                    nvme_stage_mem[size_t(b)].reset();
                    nvme_stage[size_t(b)] = nullptr;
                }
            }
        }
    }
};

}  // namespace

bool NemoChonkCuda::prompt_wants_super_window(int total) const {
    if (total < kNemoChonkSuperMinSingleChunk || !has_mma_m16n8()) return false;
    bool can_super = true;
    bool local_has_partial = false;
    for (int blk = lo; blk < hi; ++blk) {
        const auto & w = local[size_t(blk - lo)];
        if (!w.has_moe) continue;
        if (w.float_experts[0].p != nullptr || !bank) {
            can_super = false;
            break;
        }
        const int mi = w.moe_idx;
        if (mi < 0 || size_t(mi) >= moe_res_first_eligible.size() || !moe_res_first_eligible[size_t(mi)]) {
            can_super = false;
            break;
        }
        if (bank->slots(mi) < cfg.n_expert) local_has_partial = true;
    }
    const bool local_want_multi = local_has_partial && (!host_tier_enabled_in_bank || host_tier_scan_bypass);
    const bool local_want_single = local_has_partial && host_tier_scan_bypass && host_tier_enabled_in_bank &&
                                   host_tier && bank && bank->transient_scratch_slots() >= 2;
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

    bool can_super = true;
    bool local_has_partial = false;
    size_t unbuilt_bank_b = 0;
    for (int blk = lo; blk < hi; ++blk) {
        const auto & w = local[size_t(blk - lo)];
        if (!w.has_moe) continue;
        if (w.float_experts[0].p != nullptr || !bank) {
            can_super = false;
            break;
        }
        const int mi = w.moe_idx;
        if (mi < 0 || size_t(mi) >= moe_res_first_eligible.size() || !moe_res_first_eligible[size_t(mi)]) {
            can_super = false;
            break;
        }
        const int cap = bank->slots(mi);
        if (cap < cfg.n_expert) local_has_partial = true;
        if (!bank->bank_ready(mi) && size_t(mi) < moe_slot_bytes.size() && moe_slot_bytes[size_t(mi)] > 0) {
            unbuilt_bank_b += moe_slot_bytes[size_t(mi)] * size_t(cap) + kExpertBankMaxPadding;
        }
    }
    if (mtp.loaded && mtp.layer.has_moe && !mtp.layer.float_experts[0].p && bank) {
        const int mi = mtp.layer.moe_idx;
        if (mi >= 0 && !bank->bank_ready(mi) && size_t(mi) < moe_slot_bytes.size() && moe_slot_bytes[size_t(mi)] > 0) {
            unbuilt_bank_b += moe_slot_bytes[size_t(mi)] * size_t(bank->slots(mi)) + kExpertBankMaxPadding;
        }
    }

    size_t lazy_idx_b = 0;
    if (!attn_caches.empty() && capacity > uint32_t(cfg.idx_top_k)) {
        const size_t want_idx = size_t(std::min(chunk, kNemoChonkIdxChunk)) * size_t(capacity);
        if (dsa_idx_scores_cap < want_idx) lazy_idx_b = want_idx * sizeof(float);
    }

    // Activate layer-outer super-window only when cold experts spill to NVMe/disk (no HostExpertTier or
    // partial-RAM scan-bypass). When 100% of experts already live in pinned RAM (e.g. Nano 95B on 128 GiB),
    // chunked prefill with concurrent async CPU-lane offload + zero streams_buf D2H/H2D is ~2x faster.
    const bool local_needs_super = local_has_partial && (!host_tier_enabled_in_bank || host_tier_scan_bypass);

    const size_t free_vram = device_free_bytes();
    const size_t eff_free_vram = free_vram > (unbuilt_bank_b + lazy_idx_b)
                                     ? (free_vram - unbuilt_bank_b - lazy_idx_b)
                                     : 0;
    const size_t local_ranks = size_t(std::max(1, tp ? tp->local_ranks() : 1));
    const size_t avail_host = host_available_ram_bytes() / local_ranks;
    const bool multi_gpu = tp && tp->world() > 1;
    const int max_win = kNemoChonkSuperMaxPartialRam;

    const size_t max_slot_b = max_moe_slot_bytes;
    const int scr_half_est = (bank && host_tier_scan_bypass && host_tier_enabled_in_bank && host_tier)
                                 ? (bank->transient_scratch_slots() / 2)
                                 : 0;
    const uint64_t nvme_ring_b = (scr_half_est > 0 && max_slot_b > 0)
                                     ? 2u * uint64_t(scr_half_est) * uint64_t((max_slot_b + 4095u) & ~size_t(4095u))
                                     : 0u;
    const bool single_mode = (total <= chunk);
    const bool local_wants_single = single_mode && local_has_partial && host_tier_scan_bypass && scr_half_est > 0;

    int local_w = can_super
        ? nemochonk_choose_super_window(total, chunk, max_win, cfg.hidden, cfg.hc_mult,
                                        cfg.moe_latent_dim, cfg.n_expert_used,
                                        uint64_t(eff_free_vram), uint64_t(avail_host),
                                        cfg.n_expert, nvme_ring_b,
                                        /*allow_single_chunk=*/single_mode,
                                        /*single_chunk_in_vram=*/single_mode)
        : 0;
    if (can_super && local_w == 0 && nvme_ring_b > 0 && !single_mode) {
        // Optional NVMe staging falls back cleanly on OOM; never force tight-RAM hosts out of multi-chunk super-window.
        local_w = nemochonk_choose_super_window(total, chunk, max_win, cfg.hidden, cfg.hc_mult,
                                                cfg.moe_latent_dim, cfg.n_expert_used,
                                                uint64_t(eff_free_vram), uint64_t(avail_host),
                                                cfg.n_expert, 0u);
    }

    if (!multi_gpu) {
        if (single_mode) return (local_wants_single && local_w >= kNemoChonkSuperMinSingleChunk) ? local_w : 0;
        return (local_needs_super && local_w > chunk) ? local_w : 0;
    }

    struct SuperVote { int32_t max_w; int32_t want; int32_t want_single; };
    const SuperVote mine{int32_t(local_w), local_needs_super ? 1 : 0, local_wants_single ? 1 : 0};
    std::vector<SuperVote> all(size_t(tp->world()));
    tp->ctl_all_gather(&mine, all.data(), sizeof(SuperVote));
    int agreed_w = total;
    bool any_want = false;
    bool any_want_single = false;
    for (const auto & v : all) {
        agreed_w = std::min(agreed_w, int(v.max_w));
        if (v.want != 0) any_want = true;
        if (v.want_single != 0) any_want_single = true;
    }
    if (single_mode) return (any_want_single && agreed_w >= kNemoChonkSuperMinSingleChunk) ? agreed_w : 0;
    return (any_want && agreed_w > chunk) ? agreed_w : 0;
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
        const int nvme_wave_slots = (bank && host_tier_scan_bypass && host_tier_enabled_in_bank && host_tier)
                                        ? (bank->transient_scratch_slots() / 2)
                                        : 0;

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
        // Any window with W <= chunk stays resident in GPU `streams_buf` (zero h_host, zero D2H/H2D bounce),
        // even when mid-window `[INST]`/`[/INST]` cuts produce M > 1 disjoint sub-slices inside [0, W).
        const bool in_vram_streams = (W <= chunk);
        sp.allocate(W, chunk, H, S, L, E, K, s(), nvme_wave_slots, max_slot_b, in_vram_streams);
        struct ScopedStreamSlice {
            float *& ref;
            float * orig;
            ScopedStreamSlice(float *& r, float * next) noexcept : ref(r), orig(r) { ref = next; }
            ~ScopedStreamSlice() noexcept { ref = orig; }
        };
        float * const streams_base = streams_buf;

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

        auto flush_h_out = [&]() {
            if (!sp.h_stage_ready) return;
            for (int b = 0; b < 2; ++b) {
                if (!sp.h_out_pending[size_t(b)]) continue;
                nemochonk_check(cudaEventSynchronize(sp.h_out_ev[size_t(b)].get()),
                                "waiting for super-window stream D2H staging");
                std::memcpy(sp.h_host + size_t(sp.h_out_woff[size_t(b)]) * h_stride,
                            sp.h_out_stage[size_t(b)],
                            size_t(sp.h_out_nw[size_t(b)]) * h_stride * sizeof(float));
                sp.h_out_pending[size_t(b)] = false;
            }
        };
        auto upload_h_sub = [&](int woff, int nw, int slot_idx) {
            const size_t bytes = size_t(nw) * h_stride * sizeof(float);
            if (!sp.h_stage_ready) {
                nemochonk_check(cudaMemcpyAsync(streams_buf, sp.h_host + size_t(woff) * h_stride, bytes,
                                                cudaMemcpyHostToDevice, s()),
                                "uploading super-window streams");
                return;
            }
            const size_t b = size_t(slot_idx & 1);
            if (sp.h_in_pending[b]) {
                nemochonk_check(cudaEventSynchronize(sp.h_in_ev[b].get()),
                                "waiting for prior super-window stream H2D staging");
                sp.h_in_pending[b] = false;
            }
            std::memcpy(sp.h_in_stage[b], sp.h_host + size_t(woff) * h_stride, bytes);
            nemochonk_check(cudaMemcpyAsync(streams_buf, sp.h_in_stage[b], bytes, cudaMemcpyHostToDevice, s()),
                            "uploading super-window streams");
            nemochonk_check(cudaEventRecord(sp.h_in_ev[b].get(), s()), "recording super-window stream H2D");
            sp.h_in_pending[b] = true;
        };
        auto save_h_sub = [&](int dst_woff, int nw, int slot_idx, int src_tok_off = 0) {
            const size_t bytes = size_t(nw) * h_stride * sizeof(float);
            const float * src_dev = streams_buf + size_t(src_tok_off) * h_stride;
            if (!sp.h_stage_ready) {
                nemochonk_check(cudaMemcpyAsync(sp.h_host + size_t(dst_woff) * h_stride, src_dev, bytes,
                                                cudaMemcpyDeviceToHost, s()),
                                "saving super-window streams");
                return;
            }
            const size_t b = size_t(slot_idx & 1);
            if (sp.h_out_pending[b]) {
                nemochonk_check(cudaEventSynchronize(sp.h_out_ev[b].get()),
                                "waiting for prior super-window stream D2H staging");
                std::memcpy(sp.h_host + size_t(sp.h_out_woff[b]) * h_stride,
                            sp.h_out_stage[b],
                            size_t(sp.h_out_nw[b]) * h_stride * sizeof(float));
                sp.h_out_pending[b] = false;
            }
            nemochonk_check(cudaMemcpyAsync(sp.h_out_stage[b], src_dev, bytes, cudaMemcpyDeviceToHost, s()),
                            "saving super-window streams");
            nemochonk_check(cudaEventRecord(sp.h_out_ev[b].get(), s()), "recording super-window stream D2H");
            sp.h_out_woff[b] = dst_woff;
            sp.h_out_nw[b] = nw;
            sp.h_out_pending[b] = true;
        };

        const NemoChonkLayer * pending_moe = nullptr;
        for (int blk = lo; blk < hi; ++blk) {
            if (!tp && prefill_cancelled()) {
                if (!drain_streams()) {
                    fail();
                    throw std::runtime_error("nemochonk: CUDA stream drain failed during prefill cancellation");
                }
                valid = false;
                throw PrefillCancelled();
            }
            if (blk > lo && !in_vram_streams) flush_h_out();
            const auto & w = local[size_t(blk - lo)];
            const bool is_banked_moe = w.has_moe && w.float_experts[0].p == nullptr && bank != nullptr;
            const bool skip_final_moe = is_banked_moe && (blk + 1 == hi) && (hi == cfg.n_layer) &&
                                        !do_sample && !(mtp.loaded && ingest_mtp);
            const bool need_full_h_d2h = !in_vram_streams &&
                                         ((blk + 1 < hi) || (hi < cfg.n_layer) || (mtp.loaded && ingest_mtp));

            // ---------------- Pass A: sub-chunked Mixer + Shortcut Router + Shared Expert ----------------
            for (int wi = 0; wi < M; ++wi) {
                const int woff = subs[size_t(wi)].first;
                const int nw = subs[size_t(wi)].second;
                const int sub_pos = wpos + woff;
                ScopedStreamSlice stream_slice(
                    streams_buf, in_vram_streams ? (streams_base + size_t(woff) * h_stride) : streams_base);

                if (blk == lo) {
                    if (lo == 0) {
                        if (wi > 0) {
                            nemochonk_check(cudaEventSynchronize(sp.embed_ev.get()),
                                            "waiting for prior super-window embed upload");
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
                        if (wi == 0) synchronize_blocking("waiting for super-window peer relay");
                    }
                } else {
                    if (!in_vram_streams) upload_h_sub(woff, nw, wi);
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
                        project(w.router, shortcut_buf, sc_h ? input_half : nullptr, route_logits, nw);
                        project(w.latent_down, shortcut_buf, sc_h ? input_half : nullptr, lat_buf, nw);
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
                }

                if (w.is_gdp) {
                    if (sys_rel > 0 && woff + nw == sys_rel) save_gdp_layer_snap(pc_sys, w.gdp_idx);
                    if (anchor_rel > 0 && woff + nw == anchor_rel) save_gdp_layer_snap(pc_anchor, w.gdp_idx);
                }

                if (need_full_h_d2h) {
                    save_h_sub(woff, nw, wi);
                } else if (!in_vram_streams && do_sample && wi + 1 == M) {
                    save_h_sub(W - 1, 1, 0, nw - 1);
                }
            }

            if (!is_banked_moe || skip_final_moe) {
                pending_moe = nullptr;
            } else {
                // ---------------- Pass B: Expert-Major Routed MoE across ALL W tokens ----------------
                const int mi = w.moe_idx;
                nemochonk_check(cudaMemsetAsync(sp.whole_lat_acc, 0, size_t(W) * size_t(L) * sizeof(float), s()),
                                "clearing super-window latent accumulator");
                nemochonk_check(cudaEventSynchronize(route_ev.get()), "waiting for super-window routed IDs");

                const int total_asg = W * K;
                std::vector<std::vector<int>> buckets(static_cast<size_t>(E));
                for (int a = 0; a < total_asg; ++a) {
                    const int e = sp.pinned_ids[a];
                    if (e >= 0 && e < E) buckets[size_t(e)].push_back(a);
                }

                auto run_loaded_lot = [&](const Mat & u, const Mat & d,
                                          const std::vector<int> & lot_ids, const std::vector<int> & phys_slots,
                                          int slots_bank, const std::function<void()> & wait_before_first) {
                    if (lot_ids.empty() || slots_bank <= 0) return;
                    if (!u.fmt || !d.fmt)
                        throw std::runtime_error("nemochonk: super-window routed experts missing WeightFormat");
                    const int max_cap = std::max(1, int(sp.max_group_ints / size_t(slots_bank)));
                    const int single_step = std::min(sp.batch_cap, max_cap);

                    struct Entry { int slot; int exp_id; size_t beg; size_t end; };
                    bool first_slice = true;
                    auto exec_slice = [&](const std::vector<Entry> & entries, int a_batch, int cap) {
                        if (entries.empty() || a_batch <= 0 || cap <= 0) return;
                        const int buf = int(slice_seq++ & 1u);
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
                        nemochonk_check(cudaMemcpyAsync(sp.d_scatter_asg[size_t(buf)], h_asg,
                                                        size_t(a_batch) * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()),
                                        "uploading super-window scatter map");
                        if (first_slice) {
                            if (wait_before_first) wait_before_first();
                            first_slice = false;
                        }
                        nemochonk_cuda::gather_rows_h(sp.whole_lat_h, sp.d_gather_tok[size_t(buf)],
                                                      sp.d_batch_xh, a_batch, L, s());
                        if (!u.fmt->expert_gemm_with_host_counts(u, sp.d_batch_xh, expert_up_b, F,
                                                                 sp.d_counts[size_t(buf)], h_counts,
                                                                 sp.d_groups[size_t(buf)], cap, slots_bank, 1,
                                                                 /*per_slot_input=*/true, s())) {
                            throw std::runtime_error(std::string("nemochonk: super-window up GEMM refused ") + u.fmt->name());
                        }
                        nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h,
                                                                      a_batch * F, cfg.relu_clamp, s());
                        if (!d.fmt->expert_gemm_with_host_counts(d, expert_act_h, expert_down_b, L,
                                                                 sp.d_counts[size_t(buf)], h_counts,
                                                                 sp.d_groups[size_t(buf)], cap, slots_bank, 1,
                                                                 /*per_slot_input=*/true, s())) {
                            throw std::runtime_error(std::string("nemochonk: super-window down GEMM refused ") + d.fmt->name());
                        }
                        nemochonk_cuda::weighted_scatter_add_bf16_f32(expert_down_b, sp.d_scatter_asg[size_t(buf)],
                                                                      sp.whole_weights, sp.whole_lat_acc,
                                                                      a_batch, L, K, s());
                        nemochonk_check(cudaEventRecord(sp.meta_ev[size_t(buf)].get(), s()),
                                        "recording super-window metadata done");
                        sp.meta_pending[size_t(buf)] = true;
                    };

                    std::vector<Entry> cur;
                    cur.reserve(lot_ids.size());
                    int cur_asg = 0, cur_cap = 0;
                    for (size_t i = 0; i < lot_ids.size(); ++i) {
                        const int e = lot_ids[i];
                        const int slot = phys_slots[i];
                        if (slot < 0 || slot >= slots_bank) continue;
                        const size_t sz = buckets[size_t(e)].size();
                        if (sz == 0) continue;
                        if (int(sz) > single_step) {
                            if (!cur.empty()) {
                                exec_slice(cur, cur_asg, cur_cap);
                                cur.clear();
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
                            exec_slice(cur, cur_asg, cur_cap);
                            cur.clear();
                            cur_asg = cur_cap = 0;
                        }
                        cur.push_back({slot, e, 0, sz});
                        cur_asg += int(sz);
                        cur_cap = std::max(cur_cap, int(sz));
                    }
                    if (!cur.empty()) exec_slice(cur, cur_asg, cur_cap);
                };

                std::vector<int> full_slot_of;
                if (try_activate_full_bank(mi) && bank->full_bank(mi, full_slot_of)) {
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
                    const int bank_cap = bank->slots(mi);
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
                        const size_t n_pick = std::min(cands.size(), max_n);
                        if (n_pick > 0) {
                            std::partial_sort(cands.begin(), cands.begin() + ptrdiff_t(n_pick),
                                              cands.end(), [](const auto & a, const auto & b) {
                                                  if (a.first != b.first) return a.first > b.first;
                                                  return a.second < b.second;
                                              });
                        }
                        std::vector<int> picked;
                        picked.reserve(n_pick);
                        for (size_t i = 0; i < n_pick; ++i) picked.push_back(cands[i].second);
                        return picked;
                    };

                    // On the very first cold super-window (lazy bank not yet built), bootstrap the VRAM bank
                    // with up to min(bank_cap, 8) hottest tail+total experts so `bank_ready(mi)` flips true
                    // and the remaining ~E-8 cold experts run through the 3-stage NVMe||RAM||PCIe||GPU pipeline.
                    bool bootstrapped_cold = false;
                    if (!ready && sp.nvme_stage_ready && host_tier_scan_bypass &&
                        host_tier_enabled_in_bank && host_tier && bank->transient_scratch_slots() >= 2 &&
                        !cold_uniq.empty()) {
                        const auto seed_lot = pick_hot_cands(cold_uniq, size_t(std::min(bank_cap, 8)),
                                                             /*require_hot=*/false, /*inc_warm=*/false);
                        std::vector<uint8_t> in_seed(size_t(E), 0u);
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
                    const bool use_nvme_pipe = sp.nvme_stage_ready && host_tier_scan_bypass &&
                                               scr_half > 0 && scr_half <= sp.nvme_wave_cap &&
                                               size_t(mi) < moe_slot_bytes.size() &&
                                               moe_slot_bytes[size_t(mi)] > 0 &&
                                               moe_slot_bytes[size_t(mi)] <= sp.nvme_slot_stride;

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

                    // Partition cold experts into RAM-resident (8+8 transient GPU scratch, 0 VRAM evictions)
                    // and NVMe/overflow cold experts.
                    SuperExtPinGuard pin_guard;
                    std::vector<int> scr_cold_ids, lot_cold_ids;
                    std::vector<const char *> scr_cold_ptrs;
                    if (scr_half > 0 && !cold_uniq.empty()) {
                        const int active_blocks = host_tier->class_active_blocks(mi);
                        const int rem_pin = std::max(0, active_blocks - std::max(cold_wave, K));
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

                    const size_t n_scr_waves = (scr_half > 0 && !scr_cold_ids.empty())
                        ? (scr_cold_ids.size() + size_t(scr_half) - 1u) / size_t(scr_half)
                        : 0u;

                    if (use_nvme_pipe && !lot_cold_ids.empty()) {
                        // 3-stage interleaved NVMe -> PCIe -> GPU pipeline:
                        // - Keep 1 NVMe wave reading asynchronously on ReadPool into pinned nvme_stage[0..1]
                        //   (or directly into free/released HostTier blocks during cold startup, plus bounded
                        //   same-layer cold-eviction admission for the hottest tail experts on warm turns).
                        // - Overlap NVMe reads with res_uniq AND interleave RAM-cold waves (scr_cold_ids)
                        //   into the PCIe/GPU gaps while NVMe reads, double-buffering GPU transient scratch (8+8).
                        // Reuse the frequency credits already applied by `bank->begin_prefill_window()` (zero
                        // double-crediting) and bound same-layer cold-eviction admission to a small share-scaled budget.
                        std::vector<uint8_t> admit_mask(size_t(E), HostExpertTier::kAdmitInactive);
                        int cold_evict_budget = 0;
                        if (host_tier->frequency_admission()) {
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

                        const size_t n_nvme_waves = (lot_cold_ids.size() + size_t(scr_half) - 1u) / size_t(scr_half);
                        cudaStream_t h2d_stream = bank_miss_stream ? bank_miss_stream : s();
                        SuperReadIntoGuard nvme_guard{bank.get(), {}};

                        auto launch_nvme_wave = [&](size_t nwi) {
                            const int slot = int(nwi & 1u);
                            if (sp.nvme_h2d_pending[size_t(slot)] && sp.nvme_h2d_ev[size_t(slot)]) {
                                nemochonk_check(cudaEventSynchronize(sp.nvme_h2d_ev[size_t(slot)].get()),
                                                "waiting for prior NVMe staging H2D");
                                sp.nvme_h2d_pending[size_t(slot)] = false;
                            }
                            const size_t beg = nwi * size_t(scr_half);
                            const size_t cnt = std::min(size_t(scr_half), lot_cold_ids.size() - beg);
                            std::vector<int> we(lot_cold_ids.begin() + ptrdiff_t(beg),
                                                lot_cold_ids.begin() + ptrdiff_t(beg + cnt));
                            bank->begin_host_tier_read_into(mi, we, sp.nvme_stage[size_t(slot)],
                                                            sp.nvme_slot_stride, /*admit_free=*/true, nvme_guard.job,
                                                            &cold_evict_budget, &admit_mask);
                        };

                        // Start NVMe wave 0 immediately so it overlaps with res_uniq!
                        launch_nvme_wave(0);

                        if (!res_uniq.empty()) {
                            const auto lot_slots = bank->prepare_prefill_lot(mi, res_uniq, 0, false);
                            run_loaded_lot(bank->up(), bank->down(), res_uniq, lot_slots, bank_cap,
                                           [&]() { bank->wait_misses(); });
                        }

                        struct StagedWave {
                            MixedExpertCache::TransientScratchBatch batch{};
                            std::vector<int> ids;
                            std::vector<int> slots;
                            int grp = 0;
                        };
                        size_t scr_wi = 0, nvme_wi = 0;
                        auto stage_next_wave = [&](int grp, StagedWave & out) -> bool {
                            if (scr_wi >= n_scr_waves && nvme_wi >= n_nvme_waves) return false;
                            const bool take_nvme = (nvme_wi < n_nvme_waves) &&
                                                   (scr_wi >= n_scr_waves || bank->host_tier_read_into_done(nvme_guard.job));
                            if (take_nvme) {
                                const size_t cur_nwi = nvme_wi++;
                                const int slot = int(cur_nwi & 1u);
                                bank->finish_host_tier_read_into(nvme_guard.job);
                                std::vector<const char *> w_ptrs = std::move(nvme_guard.job.ptrs);
                                SuperExtPinGuard wave_pin{bank.get(), mi, std::move(nvme_guard.job.ext_blocks)};
                                const size_t beg = cur_nwi * size_t(scr_half);
                                const size_t cnt = std::min(size_t(scr_half), lot_cold_ids.size() - beg);
                                out.ids.assign(lot_cold_ids.begin() + ptrdiff_t(beg),
                                               lot_cold_ids.begin() + ptrdiff_t(beg + cnt));
                                out.batch = bank->stage_transient_scratch(mi, out.ids, w_ptrs, grp);
                                wave_pin.unpin_now();
                                nemochonk_check(cudaEventRecord(sp.nvme_h2d_ev[size_t(slot)].get(), h2d_stream),
                                                "recording NVMe staging H2D event");
                                sp.nvme_h2d_pending[size_t(slot)] = true;
                                out.grp = grp;
                                out.slots.resize(cnt);
                                for (size_t i = 0; i < cnt; ++i) out.slots[i] = out.batch.slot_base + int(i);
                                if (nvme_wi < n_nvme_waves) launch_nvme_wave(nvme_wi);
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
                            out.grp = grp;
                            out.slots.resize(cnt);
                            for (size_t i = 0; i < cnt; ++i) out.slots[i] = out.batch.slot_base + int(i);
                            return true;
                        };

                        StagedWave cur{};
                        bool have_cur = stage_next_wave(0, cur);
                        while (have_cur) {
                            StagedWave next{};
                            const bool have_next = stage_next_wave(cur.grp ^ 1, next);
                            run_loaded_lot(cur.batch.up, cur.batch.down, cur.ids, cur.slots, scr_slots,
                                           [&]() { bank->wait_transient_scratch(cur.grp); });
                            bank->release_transient_scratch(cur.grp);
                            cur = std::move(next);
                            have_cur = have_next;
                        }
                        pin_guard.unpin_now();
                    } else {
                        auto stage_scr_wave = [&](size_t wi, int grp) -> MixedExpertCache::TransientScratchBatch {
                            const size_t beg = wi * size_t(scr_half);
                            const size_t cnt = std::min(size_t(scr_half), scr_cold_ids.size() - beg);
                            std::vector<int> we(scr_cold_ids.begin() + ptrdiff_t(beg),
                                                scr_cold_ids.begin() + ptrdiff_t(beg + cnt));
                            std::vector<const char *> wp(scr_cold_ptrs.begin() + ptrdiff_t(beg),
                                                         scr_cold_ptrs.begin() + ptrdiff_t(beg + cnt));
                            return bank->stage_transient_scratch(mi, we, wp, grp);
                        };

                        MixedExpertCache::TransientScratchBatch cur_scr{};
                        if (n_scr_waves > 0) cur_scr = stage_scr_wave(0, 0);

                        if (!res_uniq.empty()) {
                            const auto lot_slots = bank->prepare_prefill_lot(mi, res_uniq, 0, false);
                            run_loaded_lot(bank->up(), bank->down(), res_uniq, lot_slots, bank_cap,
                                           [&]() { bank->wait_misses(); });
                        }
                        if (n_scr_waves > 0) {
                            for (size_t wi = 0; wi < n_scr_waves; ++wi) {
                                const int grp = int(wi & 1u);
                                MixedExpertCache::TransientScratchBatch next_scr{};
                                if (wi + 1u < n_scr_waves) next_scr = stage_scr_wave(wi + 1u, int((wi + 1u) & 1u));
                                const size_t beg = wi * size_t(scr_half);
                                const size_t cnt = std::min(size_t(scr_half), scr_cold_ids.size() - beg);
                                std::vector<int> wave_ids(scr_cold_ids.begin() + ptrdiff_t(beg),
                                                          scr_cold_ids.begin() + ptrdiff_t(beg + cnt));
                                std::vector<int> wave_slots(cnt);
                                for (size_t i = 0; i < cnt; ++i) wave_slots[i] = cur_scr.slot_base + int(i);
                                run_loaded_lot(cur_scr.up, cur_scr.down, wave_ids, wave_slots, scr_slots,
                                               [&]() { bank->wait_transient_scratch(grp); });
                                bank->release_transient_scratch(grp);
                                if (wi + 1u < n_scr_waves) cur_scr = next_scr;
                            }
                            // All transient scratch DMAs are fenced via stage_transient_scratch -> tier_epoch();
                            // unpin now so lot_cold_ids / hot_lot below can use the full HostTier class capacity.
                            pin_guard.unpin_now();
                        }

                        const int rem_blocks = (host_tier_enabled_in_bank && host_tier)
                            ? std::max(0, host_tier->class_active_blocks(mi) - int(pin_guard.ext_blocks.size()))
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
                        pin_guard.unpin_now();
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

        // ---------------- Finalize: Peer Relay Send OR Final Logits + MTP KV-Only Ingest ----------------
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
