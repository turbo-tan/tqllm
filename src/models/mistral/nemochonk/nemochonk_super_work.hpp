#pragma once
// Internal RAII staging & guard helpers for NemoChonk layer-outer super-window prefill.
#include "nemochonk_cuda_impl.hpp"

#include "device_free.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <exception>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace tqllm {
namespace nemochonk_detail {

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

    int batch_cap = 0;
    size_t max_group_ints = 0;

    float * h_host = nullptr;  // transient mmap/malloc [W, hc_mult, hidden] freed on super-window exit
    size_t h_host_bytes = 0;
    bool h_host_reg = false;   // true iff h_host is temporarily cudaHostRegister'd for this super-window
    cudaStream_t owner_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    std::array<float *, 2> h_in_stage{nullptr, nullptr};
    std::array<float *, 2> h_out_stage{nullptr, nullptr};
    std::array<cudaEvent_t, 2> h_in_ev{nullptr, nullptr};
    std::array<cudaEvent_t, 2> h_out_ev{nullptr, nullptr};
    std::array<bool, 2> h_in_pending{false, false};
    std::array<bool, 2> h_out_pending{false, false};
    std::array<int, 2> h_out_woff{0, 0};
    std::array<int, 2> h_out_nw{0, 0};
    bool h_stage_ready = false;
    int * pinned_ids = nullptr;                   // borrowed from sw_cache [W, K]
    std::array<int *, 2> h_meta{nullptr, nullptr};  // borrowed from sw_cache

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
    std::vector<EventPtr> sub_done_ev;

    // Double-buffered pinned host staging ring (borrowed from NemoChonkCuda::sw_cache) for 3-stage
    // async NVMe -> PCIe -> GPU super-window waves (up to max(scr_half, 24) experts per NVMe wave).
    std::array<char *, 2> nvme_stage{nullptr, nullptr};
    std::array<cudaEvent_t, 2> nvme_h2d_ev{nullptr, nullptr};
    std::array<bool, 2> nvme_h2d_pending{false, false};
    size_t nvme_slot_stride = 0;
    int nvme_wave_cap = 0;
    bool nvme_stage_ready = false;

    // Concurrent CPU-lane prefill staging (borrowed from pinned_cpu_x / NemoChonkCuda::sw_cache).
    __half * h_lat_h = nullptr;
    uint16_t * h_cpu_out = nullptr;
    int * h_cpu_asg = nullptr;
    cudaEvent_t cpu_out_ev = nullptr;
    bool cpu_out_pending = false;
    size_t sw_cpu_cap = 0;

    // Optional temporary VRAM streams buffer when W > chunk fits safely in free VRAM (eliminates all PCIe
    // and host-RAM stream D2H/H2D bounce on medium incremental prefills).
    NemoChonkAlloc vram_streams_mem;
    float * vram_streams = nullptr;

    // Optional single-chunk alternate device streams buffer (34.6 MiB on Flash) when `!in_vram_streams`,
    // enabling async `miss_stream` H2D/D2H ping-pong completely overlapped with Pass-A GPU compute.
    NemoChonkAlloc streams_alt_mem;
    float * streams_alt = nullptr;
    std::array<EventPtr, 2> dev_h2d_ev, dev_comp_ev, dev_d2h_ev;
    std::array<bool, 2> dev_h2d_pending{false, false};
    std::array<bool, 2> dev_d2h_pending{false, false};
    EventPtr pass_a_done_ev;

    // Optional transient FP16 dequant + borrowed Pass-B transient-scratch buffers (separate whenever VRAM
    // allows so Pass-A dequant and Pass-B scratch never serialize `copy_s`; freed at end of prefill).
    NemoChonkAlloc temp_dequant_mem;
    NemoChonkAlloc temp_ext_scr_mem;

    // Optional transient MMQ INT8 expert GEMM buffers (Pass B only, disjoint from Pass A / Pass C on s()).
    // Aliases `i8_gemm->w8()` when large enough (0 extra VRAM), else allocates transiently when free VRAM allows.
    NemoChonkAlloc mq_act_mem;
    NemoChonkAlloc d_tiles_mem;
    void * mq_act = nullptr;
    size_t mq_act_bytes = 0;
    int2 * d_tiles = nullptr;
    int tiles_cap = 0;

    ~NemoChonkSuperWork() noexcept {
        if (cpu_out_pending && cpu_out_ev) (void)cudaEventSynchronize(cpu_out_ev);
        for (int b = 0; b < 2; ++b) {
            if (nvme_h2d_pending[size_t(b)] && nvme_h2d_ev[size_t(b)])
                (void)cudaEventSynchronize(nvme_h2d_ev[size_t(b)]);
            if (h_in_pending[size_t(b)] && h_in_ev[size_t(b)])
                (void)cudaEventSynchronize(h_in_ev[size_t(b)]);
            if (h_out_pending[size_t(b)] && h_out_ev[size_t(b)])
                (void)cudaEventSynchronize(h_out_ev[size_t(b)]);
            if (dev_h2d_pending[size_t(b)] && dev_h2d_ev[size_t(b)])
                (void)cudaEventSynchronize(dev_h2d_ev[size_t(b)].get());
            if (dev_d2h_pending[size_t(b)] && dev_d2h_ev[size_t(b)])
                (void)cudaEventSynchronize(dev_d2h_ev[size_t(b)].get());
            if (meta_pending[size_t(b)] && meta_ev[size_t(b)])
                (void)cudaEventSynchronize(meta_ev[size_t(b)].get());
        }
        if (h_host != nullptr || std::uncaught_exceptions() > 0) {
            if (owner_stream) (void)cudaStreamSynchronize(owner_stream);
            if (copy_stream && copy_stream != owner_stream) (void)cudaStreamSynchronize(copy_stream);
        }
        if (h_host_reg && h_host) {
            (void)cudaHostUnregister(h_host);
            (void)cudaGetLastError();
            h_host_reg = false;
        }
        if (h_host) {
#if defined(__linux__)
            nemochonk_munmap_host_chunk(h_host, h_host_bytes);
#else
            std::free(h_host);
#endif
            h_host = nullptr;
            h_host_bytes = 0;
        }
    }

    static EventPtr make_opt_event(unsigned flags) noexcept {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, flags) != cudaSuccess) {
            (void)cudaGetLastError();
            return {};
        }
        return EventPtr(ev);
    }

    void allocate(int tokens, int chunk, int H, int S, int L, int E, int K, cudaStream_t stream,
                  cudaStream_t async_copy_stream, NemoChonkCuda::SuperStageCache & cache,
                  int scr_half, size_t max_expert_slot_bytes,
                  bool in_vram_streams, bool want_cpu_stage, __half * shared_pinned_cpu_x,
                  int n_subs, bool allow_streams_alt = false) {
        const int W = tokens;
        owner_stream = stream;
        copy_stream = async_copy_stream;
        const int eff_chunk = std::min(chunk, W);
        batch_cap = eff_chunk * K;
        max_group_ints = size_t(E) * size_t(eff_chunk);

        auto dev_alloc = [](NemoChonkAlloc & owner, size_t bytes, const char * what) -> void * {
            void * p = nullptr;
            nemochonk_check(cudaMalloc(&p, bytes), what);
            owner.reset(p);
            return p;
        };

        if (!in_vram_streams) {
            const size_t raw_h_bytes = size_t(W) * size_t(S) * size_t(H) * sizeof(float);
#if defined(__linux__)
            size_t mapped_b = 0;
            void * mp = nemochonk_mmap_host_chunk(raw_h_bytes, /*align_2m=*/false, mapped_b);
            if (!mp || mapped_b == 0) throw std::bad_alloc();
            h_host = static_cast<float *>(mp);
            h_host_bytes = mapped_b;
            // Temporarily page-lock h_host for this super-window (~50 ms reg / ~15 ms unreg+munmap),
            // eliminating Pass-A CPU memcpy bounce and releasing all physical RAM immediately on exit.
            if (cudaHostRegister(h_host, h_host_bytes, cudaHostRegisterPortable) == cudaSuccess) {
                h_host_reg = true;
            } else {
                (void)cudaGetLastError();
            }
#else
            const size_t h_bytes = (raw_h_bytes + 4095u) & ~size_t(4095u);
            auto * mp = static_cast<float *>(std::malloc(h_bytes));
            if (!mp) throw std::bad_alloc();
            h_host = mp;
            h_host_bytes = h_bytes;
#endif
            const size_t stage_bytes = size_t(chunk) * size_t(S) * size_t(H) * sizeof(float);
            // Only allocate double-buffered pinned H2D/D2H staging ring when h_host is pageable and unregistered.
            if (!h_host_reg) {
                if (cache.h_in[0].bytes < stage_bytes || !cache.h_in[0].get() || !cache.h_out[0].get()) {
                    std::array<NemoChonkCuda::SuperStageCache::PinnedBuf<float>, 2> tmp_in, tmp_out;
                    std::array<EventPtr, 2> tmp_iev, tmp_oev;
                    bool ok = true;
                    for (int b = 0; b < 2 && ok; ++b) {
                        if (!tmp_in[size_t(b)].ensure(stage_bytes, false) ||
                            !tmp_out[size_t(b)].ensure(stage_bytes, false)) { ok = false; break; }
                        tmp_iev[size_t(b)] = make_opt_event(cudaEventBlockingSync | cudaEventDisableTiming);
                        tmp_oev[size_t(b)] = make_opt_event(cudaEventBlockingSync | cudaEventDisableTiming);
                        if (!tmp_iev[size_t(b)] || !tmp_oev[size_t(b)]) { ok = false; break; }
                    }
                    if (ok) {
                        for (int b = 0; b < 2; ++b) {
                            cache.h_in[size_t(b)] = std::move(tmp_in[size_t(b)]);
                            cache.h_out[size_t(b)] = std::move(tmp_out[size_t(b)]);
                            cache.h_in_ev[size_t(b)].reset(tmp_iev[size_t(b)].release());
                            cache.h_out_ev[size_t(b)].reset(tmp_oev[size_t(b)].release());
                        }
                    }
                }
                if (cache.h_in[0].bytes >= stage_bytes && cache.h_in[0].get() && cache.h_out[0].get()) {
                    for (int b = 0; b < 2; ++b) {
                        h_in_stage[size_t(b)] = cache.h_in[size_t(b)].get();
                        h_out_stage[size_t(b)] = cache.h_out[size_t(b)].get();
                        h_in_ev[size_t(b)] = cache.h_in_ev[size_t(b)].get();
                        h_out_ev[size_t(b)] = cache.h_out_ev[size_t(b)].get();
                    }
                    h_stage_ready = true;
                }
            }
            if ((h_host_reg || h_stage_ready) && allow_streams_alt && n_subs >= 2) {
                void * p_alt = nullptr;
                if (cudaMalloc(&p_alt, stage_bytes) == cudaSuccess && p_alt) {
                    NemoChonkAlloc tmp_alt(p_alt);
                    std::array<EventPtr, 2> e_h2d, e_comp, e_d2h;
                    bool ev_ok = true;
                    for (int b = 0; b < 2 && ev_ok; ++b) {
                        e_h2d[size_t(b)] = make_opt_event(cudaEventDisableTiming);
                        e_comp[size_t(b)] = make_opt_event(cudaEventDisableTiming);
                        e_d2h[size_t(b)] = make_opt_event(cudaEventDisableTiming);
                        if (!e_h2d[size_t(b)] || !e_comp[size_t(b)] || !e_d2h[size_t(b)]) ev_ok = false;
                    }
                    if (ev_ok) {
                        streams_alt_mem = std::move(tmp_alt);
                        streams_alt = static_cast<float *>(streams_alt_mem.get());
                        dev_h2d_ev = std::move(e_h2d);
                        dev_comp_ev = std::move(e_comp);
                        dev_d2h_ev = std::move(e_d2h);
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
        }

        const size_t ids_bytes = size_t(W) * size_t(K) * sizeof(int);
        cache.pinned_ids.ensure(ids_bytes, true, "allocating super-window pinned routed IDs");
        pinned_ids = cache.pinned_ids.get();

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
        const size_t meta_bytes = meta_ints * sizeof(int);
        for (int b = 0; b < 2; ++b) {
            cache.h_meta[size_t(b)].ensure(meta_bytes, true, "allocating super-window pinned metadata");
            h_meta[size_t(b)] = cache.h_meta[size_t(b)].get();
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
        cudaEvent_t pev = nullptr;
        nemochonk_check(cudaEventCreateWithFlags(&pev, cudaEventDisableTiming),
                        "creating super-window pass-a done event");
        pass_a_done_ev.reset(pev);
        sub_done_ev.clear();
        sub_done_ev.reserve(size_t(std::max(0, n_subs)));
        for (int si = 0; si < n_subs; ++si) {
            cudaEvent_t rsev = nullptr;
            nemochonk_check(cudaEventCreateWithFlags(&rsev, cudaEventDisableTiming),
                            "creating super-window sub-chunk route event");
            sub_done_ev.emplace_back(rsev);
        }

        if (scr_half > 0 && max_expert_slot_bytes > 0) {
            const size_t stride = (max_expert_slot_bytes + 4095u) & ~size_t(4095u);
            const int target_wave = std::max(scr_half, 24);
            if (cache.nvme_cap < target_wave || cache.nvme_stride < stride || !cache.nvme[0].get() || !cache.nvme[1].get()) {
                const std::array<int, 3> cands{target_wave, std::max(scr_half, target_wave / 2), scr_half};
                int prev_cap = -1;
                for (int cap : cands) {
                    if (cap == prev_cap) continue;
                    prev_cap = cap;
                    if (cache.nvme[0].get() && cache.nvme[1].get() && cache.nvme_stride >= stride && cap <= cache.nvme_cap) break;
                    const size_t buf_b = size_t(cap) * stride;
                    std::array<NemoChonkCuda::SuperStageCache::PinnedBuf<char>, 2> tmp_mem;
                    std::array<EventPtr, 2> tmp_ev;
                    bool ok = true;
                    for (int b = 0; b < 2 && ok; ++b) {
                        if (!tmp_mem[size_t(b)].ensure(buf_b, false)) { ok = false; break; }
                        tmp_ev[size_t(b)] = make_opt_event(cudaEventBlockingSync | cudaEventDisableTiming);
                        if (!tmp_ev[size_t(b)]) { ok = false; break; }
                    }
                    if (ok) {
                        for (int b = 0; b < 2; ++b) {
                            cache.nvme[size_t(b)] = std::move(tmp_mem[size_t(b)]);
                            cache.nvme_ev[size_t(b)].reset(tmp_ev[size_t(b)].release());
                        }
                        cache.nvme_stride = stride;
                        cache.nvme_cap = cap;
                        break;
                    }
                }
            }
            if (cache.nvme[0].get() && cache.nvme[1].get() && cache.nvme_stride >= stride && cache.nvme_cap >= scr_half) {
                for (int b = 0; b < 2; ++b) {
                    nvme_stage[size_t(b)] = cache.nvme[size_t(b)].get();
                    nvme_h2d_ev[size_t(b)] = cache.nvme_ev[size_t(b)].get();
                }
                nvme_slot_stride = cache.nvme_stride;
                nvme_wave_cap = cache.nvme_cap;
                nvme_stage_ready = true;
            }
        }

        if (want_cpu_stage && batch_cap > 0) {
            const size_t total_asg = size_t(W) * size_t(K);
            const size_t cap_asg = std::min<size_t>(total_asg, 16384u);
            const size_t need_out = cap_asg * size_t(L) * sizeof(uint16_t);
            const size_t need_asg = cap_asg * sizeof(int);
            const bool reuse_lat = (W <= chunk && shared_pinned_cpu_x != nullptr);
            const size_t need_lat = reuse_lat ? 0u : size_t(W) * size_t(L) * sizeof(__half);
            const size_t add_b =
                (reuse_lat || cache.cpu_lat.bytes >= need_lat ? 0u : need_lat) +
                (cache.cpu_out.bytes >= need_out ? 0u : need_out) +
                (cache.cpu_asg.bytes >= need_asg ? 0u : need_asg);
            constexpr size_t kSwCpuHostSpare = size_t(512) << 20;
            const bool host_ok = (add_b == 0u) || (host_available_ram_bytes() >= add_b + kSwCpuHostSpare);
            bool ok = host_ok &&
                      (reuse_lat || cache.cpu_lat.ensure(need_lat, false)) &&
                      cache.cpu_out.ensure(need_out, false) &&
                      cache.cpu_asg.ensure(need_asg, false);
            if (ok && !cache.cpu_out_ev) {
                EventPtr ev = make_opt_event(cudaEventBlockingSync | cudaEventDisableTiming);
                if (ev) cache.cpu_out_ev.reset(ev.release());
                else ok = false;
            }
            if (ok && cache.cpu_out.get() && cache.cpu_asg.get() && cache.cpu_out_ev) {
                h_lat_h = reuse_lat ? shared_pinned_cpu_x : cache.cpu_lat.get();
                h_cpu_out = cache.cpu_out.get();
                h_cpu_asg = cache.cpu_asg.get();
                cpu_out_ev = cache.cpu_out_ev.get();
                sw_cpu_cap = cap_asg;
            }
        }
    }

    // Borrow transient Pass-A FP16 dequant_half and/or Pass-B external transient scratch (separate buffers
    // whenever free VRAM fits both so copy_s never serializes behind Pass A; aliased fallback on tight VRAM).
    bool borrow_dequant_and_scratch(bool want_dq, size_t dq_elems, bool want_ext_scr, int sw_slots,
                                    size_t max_slot_b, size_t free_v, size_t need_pad,
                                    __half *& dequant_half, size_t & dequant_half_elems,
                                    MixedExpertCache * bank, bool & attached_scratch) {
        attached_scratch = false;
        sw_slots &= ~1;
        if (!bank || sw_slots < 2 || max_slot_b == 0) want_ext_scr = false;
        if (dq_elems == 0) want_dq = false;
        if (!want_dq && !want_ext_scr) return false;
        const size_t dq_b = want_dq ? (dq_elems * sizeof(__half)) : 0u;
        auto scr_bytes_for = [&](int slots) -> size_t {
            return max_slot_b * size_t(slots) + 6u * (size_t(65536) + 256u);
        };
        int ext_slots = want_ext_scr ? sw_slots : 0;
        const size_t full_scr_b = want_ext_scr ? scr_bytes_for(ext_slots) : 0u;
        if (want_dq && want_ext_scr && free_v > need_pad + dq_b + full_scr_b) {
            void *p_dq = nullptr, *p_scr = nullptr;
            if (cudaMalloc(&p_dq, dq_b) == cudaSuccess && p_dq &&
                cudaMalloc(&p_scr, full_scr_b) == cudaSuccess && p_scr) {
                temp_dequant_mem.reset(p_dq);
                temp_ext_scr_mem.reset(p_scr);
                bank->attach_external_transient_scratch(p_scr, full_scr_b, ext_slots);
                attached_scratch = bank->transient_scratch_slots() >= 2;
                dequant_half = static_cast<__half *>(p_dq);
                dequant_half_elems = dq_elems;
                return false;  // separate buffers -> no Pass-A/Pass-B aliasing
            }
            (void)cudaGetLastError();
            if (p_dq) (void)cudaFree(p_dq);
            if (p_scr) (void)cudaFree(p_scr);
        }
        size_t alloc_b = 0;
        bool enable_dq = false;
        if (want_dq && want_ext_scr && free_v > need_pad + std::max(dq_b, full_scr_b)) {
            alloc_b = std::max(dq_b, full_scr_b);
            enable_dq = true;
        } else if (want_dq && !want_ext_scr && free_v > need_pad + dq_b) {
            alloc_b = dq_b;
            enable_dq = true;
        }
        if (alloc_b == 0 && want_ext_scr) {
            for (int sl = sw_slots; sl >= 2; sl -= 2) {
                const size_t sb = scr_bytes_for(sl);
                if (free_v > need_pad + sb) {
                    alloc_b = sb;
                    ext_slots = sl;
                    enable_dq = want_dq && (sb >= dq_b);
                    break;
                }
            }
        }
        if (alloc_b > 0) {
            void * p_dq = nullptr;
            if (cudaMalloc(&p_dq, alloc_b) == cudaSuccess && p_dq) {
                temp_dequant_mem.reset(p_dq);
                if (enable_dq) {
                    dequant_half = static_cast<__half *>(p_dq);
                    dequant_half_elems = dq_elems;
                }
                if (want_ext_scr && ext_slots >= 2) {
                    bank->attach_external_transient_scratch(p_dq, alloc_b, ext_slots);
                    attached_scratch = bank->transient_scratch_slots() >= 2;
                    return attached_scratch && enable_dq;  // aliased iff both dequant_half and scratch use p_dq
                }
            } else {
                (void)cudaGetLastError();
            }
        }
        return false;
    }

    // Attach MMQ INT8 activation + tile-list scratch for Pass B.
    // Sub-aliases both mq_act and d_tiles inside alias_mq_buf (e.g. i8_gemm->w8()) when large enough (0 extra VRAM).
    void attach_mmq_scratch(size_t need_mq_b, int need_tiles, void * alias_mq_buf, size_t alias_mq_bytes,
                            size_t free_v, size_t need_pad) noexcept {
        if (need_mq_b == 0 || need_tiles <= 0) return;
        const size_t tiles_b = size_t(need_tiles) * sizeof(int2);
        const size_t aligned_mq = (need_mq_b <= std::numeric_limits<size_t>::max() - 255u)
                                      ? ((need_mq_b + 255u) & ~size_t(255u))
                                      : 0u;
        if (alias_mq_buf && aligned_mq > 0 && alias_mq_bytes >= aligned_mq &&
            (alias_mq_bytes - aligned_mq) >= tiles_b) {
            mq_act = alias_mq_buf;
            mq_act_bytes = need_mq_b;
            d_tiles = reinterpret_cast<int2 *>(static_cast<char *>(alias_mq_buf) + aligned_mq);
            tiles_cap = need_tiles;
            return;
        }
        const size_t headroom = (free_v > need_pad) ? (free_v - need_pad) : 0u;
        void * p_act = nullptr;
        NemoChonkAlloc tmp_act;
        if (alias_mq_buf && alias_mq_bytes >= need_mq_b) {
            if (headroom < tiles_b) return;
            p_act = alias_mq_buf;
        } else {
            if (headroom < need_mq_b || (headroom - need_mq_b) < tiles_b) return;
            if (cudaMalloc(&p_act, need_mq_b) != cudaSuccess || !p_act) {
                (void)cudaGetLastError();
                return;
            }
            tmp_act.reset(p_act);
        }
        void * p_tiles = nullptr;
        if (cudaMalloc(&p_tiles, tiles_b) != cudaSuccess || !p_tiles) {
            (void)cudaGetLastError();
            return;
        }
        mq_act_mem = std::move(tmp_act);
        d_tiles_mem.reset(p_tiles);
        mq_act = p_act;
        mq_act_bytes = need_mq_b;
        d_tiles = static_cast<int2 *>(p_tiles);
        tiles_cap = need_tiles;
    }
};

}  // namespace nemochonk_detail
}  // namespace tqllm
