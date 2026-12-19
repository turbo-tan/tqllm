#pragma once
// Internal RAII staging & guard helpers for NemoChonk layer-outer super-window prefill.
#include "nemochonk_cuda_impl.hpp"

#include "device_free.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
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

    int W = 0;
    int batch_cap = 0;
    size_t max_group_ints = 0;

    float * h_host = nullptr;  // pinned or pageable [W, hc_mult, hidden]
    bool h_host_reg = false;   // true iff h_host is temporarily cudaHostRegister'd for this super-window
    cudaStream_t owner_stream = nullptr;
    std::array<float *, 2> h_in_stage{nullptr, nullptr};
    std::array<float *, 2> h_out_stage{nullptr, nullptr};
    std::array<cudaEvent_t, 2> h_in_ev{nullptr, nullptr};
    std::array<cudaEvent_t, 2> h_out_ev{nullptr, nullptr};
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
    std::vector<EventPtr> sub_done_ev;

    // Double-buffered pinned host staging ring (borrowed from NemoChonkCuda::sw_cache) for 3-stage
    // async NVMe -> PCIe -> GPU super-window waves (up to 3 * scr_half = 24 experts per NVMe wave).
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
    // and host-RAM stream D2H/H2D bounce on medium incremental prefills like T2/T3).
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
    __half * temp_dequant = nullptr;
    size_t temp_dequant_bytes = 0;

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
        if (h_host_reg && h_host) {
            if (owner_stream) (void)cudaStreamSynchronize(owner_stream);
            (void)cudaHostUnregister(h_host);
            h_host_reg = false;
        }
    }

    void allocate(int tokens, int chunk, int H, int S, int L, int E, int K, cudaStream_t stream,
                  NemoChonkCuda::SuperStageCache & cache,
                  int scr_half, size_t max_expert_slot_bytes,
                  bool in_vram_streams, bool want_cpu_stage, __half * shared_pinned_cpu_x,
                  size_t local_ranks, int n_subs, bool allow_streams_alt = false) {
        W = tokens;
        owner_stream = stream;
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
            const size_t h_bytes = (size_t(W) * size_t(S) * size_t(H) * sizeof(float) + 4095u) & ~size_t(4095u);
            (void)local_ranks;
            if (cache.h_host_bytes < h_bytes || !cache.h_host) {
                float * p = nullptr;
#if defined(__linux__)
                void * mp = nullptr;
                if (posix_memalign(&mp, 4096u, h_bytes) == 0 && mp) p = static_cast<float *>(mp);
#else
                p = static_cast<float *>(std::malloc(h_bytes));
#endif
                if (!p) throw std::bad_alloc();
                if (cache.h_host) {
                    if (cache.h_host_pinned) (void)cudaFreeHost(cache.h_host);
                    else std::free(cache.h_host);
                }
                cache.h_host = p;
                cache.h_host_bytes = h_bytes;
                cache.h_host_pinned = false;
            }
            h_host = cache.h_host;
#if defined(__linux__)
            // Temporarily page-lock h_host for the duration of this super-window (~50 ms reg / ~7 ms unreg),
            // eliminating 100% of Pass-A CPU memcpy bounce (~62 GB) without consuming permanent HostTier RAM.
            if (!cache.h_host_pinned && (reinterpret_cast<uintptr_t>(h_host) & 4095u) == 0) {
                if (cudaHostRegister(h_host, cache.h_host_bytes, cudaHostRegisterPortable) == cudaSuccess) {
                    h_host_reg = true;
                } else {
                    (void)cudaGetLastError();
                }
            }
#endif
            const size_t stage_bytes = size_t(chunk) * size_t(S) * size_t(H) * sizeof(float);
            // Only allocate double-buffered pinned H2D/D2H staging ring when h_host is pageable and unregistered.
            if (!cache.h_host_pinned && !h_host_reg) {
                if (cache.h_stage_bytes < stage_bytes || !cache.h_in[0] || !cache.h_out[0]) {
                    std::array<void *, 2> tmp_in{nullptr, nullptr}, tmp_out{nullptr, nullptr};
                    std::array<bool, 2> tmp_in_thp{false, false}, tmp_out_thp{false, false};
                    std::array<EventPtr, 2> tmp_iev, tmp_oev;
                    bool ok = true;
                    for (int b = 0; b < 2 && ok; ++b) {
                        tmp_in[size_t(b)] = NemoChonkCuda::SuperStageCache::alloc_fast_pinned(stage_bytes, tmp_in_thp[size_t(b)]);
                        if (!tmp_in[size_t(b)]) { ok = false; break; }
                        tmp_out[size_t(b)] = NemoChonkCuda::SuperStageCache::alloc_fast_pinned(stage_bytes, tmp_out_thp[size_t(b)]);
                        if (!tmp_out[size_t(b)]) { ok = false; break; }
                        cudaEvent_t iev = nullptr, oev = nullptr;
                        if (cudaEventCreateWithFlags(&iev, cudaEventBlockingSync | cudaEventDisableTiming) != cudaSuccess ||
                            cudaEventCreateWithFlags(&oev, cudaEventBlockingSync | cudaEventDisableTiming) != cudaSuccess) {
                            (void)cudaGetLastError();
                            if (iev) cudaEventDestroy(iev);
                            if (oev) cudaEventDestroy(oev);
                            ok = false;
                            break;
                        }
                        tmp_iev[size_t(b)].reset(iev);
                        tmp_oev[size_t(b)].reset(oev);
                    }
                    if (ok) {
                        for (int b = 0; b < 2; ++b) {
                            if (cache.h_in_thp[size_t(b)]) NemoChonkCuda::SuperStageCache::free_fast_pinned(cache.h_in[size_t(b)], true);
                            else cache.h_in_mem[size_t(b)].reset();
                            if (cache.h_out_thp[size_t(b)]) NemoChonkCuda::SuperStageCache::free_fast_pinned(cache.h_out[size_t(b)], true);
                            else cache.h_out_mem[size_t(b)].reset();
                            cache.h_in_thp[size_t(b)] = tmp_in_thp[size_t(b)];
                            cache.h_out_thp[size_t(b)] = tmp_out_thp[size_t(b)];
                            if (!tmp_in_thp[size_t(b)]) cache.h_in_mem[size_t(b)].reset(tmp_in[size_t(b)]);
                            if (!tmp_out_thp[size_t(b)]) cache.h_out_mem[size_t(b)].reset(tmp_out[size_t(b)]);
                            cache.h_in[size_t(b)] = static_cast<float *>(tmp_in[size_t(b)]);
                            cache.h_out[size_t(b)] = static_cast<float *>(tmp_out[size_t(b)]);
                            cache.h_in_ev[size_t(b)].reset(tmp_iev[size_t(b)].release());
                            cache.h_out_ev[size_t(b)].reset(tmp_oev[size_t(b)].release());
                        }
                        cache.h_stage_bytes = stage_bytes;
                    } else {
                        for (int b = 0; b < 2; ++b) {
                            NemoChonkCuda::SuperStageCache::free_fast_pinned(tmp_in[size_t(b)], tmp_in_thp[size_t(b)]);
                            NemoChonkCuda::SuperStageCache::free_fast_pinned(tmp_out[size_t(b)], tmp_out_thp[size_t(b)]);
                        }
                    }
                }
                if (cache.h_stage_bytes >= stage_bytes && cache.h_in[0] && cache.h_out[0]) {
                    for (int b = 0; b < 2; ++b) {
                        h_in_stage[size_t(b)] = cache.h_in[size_t(b)];
                        h_out_stage[size_t(b)] = cache.h_out[size_t(b)];
                        h_in_ev[size_t(b)] = cache.h_in_ev[size_t(b)].get();
                        h_out_ev[size_t(b)] = cache.h_out_ev[size_t(b)].get();
                    }
                    h_stage_ready = true;
                }
            }
            if ((h_host_reg || h_stage_ready) && allow_streams_alt && n_subs >= 2) {
                    void * p_alt = nullptr;
                    if (cudaMalloc(&p_alt, stage_bytes) == cudaSuccess && p_alt) {
                        bool ev_ok = true;
                        for (int b = 0; b < 2 && ev_ok; ++b) {
                            cudaEvent_t e1 = nullptr, e2 = nullptr, e3 = nullptr;
                            if (cudaEventCreateWithFlags(&e1, cudaEventDisableTiming) != cudaSuccess ||
                                cudaEventCreateWithFlags(&e2, cudaEventDisableTiming) != cudaSuccess ||
                                cudaEventCreateWithFlags(&e3, cudaEventDisableTiming) != cudaSuccess) {
                                (void)cudaGetLastError();
                                if (e1) cudaEventDestroy(e1);
                                if (e2) cudaEventDestroy(e2);
                                if (e3) cudaEventDestroy(e3);
                                ev_ok = false;
                                break;
                            }
                            dev_h2d_ev[size_t(b)].reset(e1);
                            dev_comp_ev[size_t(b)].reset(e2);
                            dev_d2h_ev[size_t(b)].reset(e3);
                        }
                        if (ev_ok) {
                            streams_alt_mem.reset(p_alt);
                            streams_alt = static_cast<float *>(p_alt);
                        } else {
                            (void)cudaFree(p_alt);
                            for (int b = 0; b < 2; ++b) {
                                dev_h2d_ev[size_t(b)].reset();
                                dev_comp_ev[size_t(b)].reset();
                                dev_d2h_ev[size_t(b)].reset();
                            }
                        }
                    } else {
                        (void)cudaGetLastError();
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
            if (cache.nvme_cap < target_wave || cache.nvme_stride < stride || !cache.nvme[0] || !cache.nvme[1]) {
                const std::array<int, 3> cands{target_wave, std::max(scr_half, std::min(target_wave, scr_half * 3)), scr_half};
                for (int cap : cands) {
                    if (cache.nvme[0] && cache.nvme[1] && cache.nvme_stride >= stride && cap <= cache.nvme_cap) break;
                    const size_t buf_b = size_t(cap) * stride;
                    std::array<void *, 2> tmp_ptr{nullptr, nullptr};
                    std::array<bool, 2> tmp_thp{false, false};
                    std::array<EventPtr, 2> tmp_ev;
                    bool ok = true;
                    for (int b = 0; b < 2 && ok; ++b) {
                        tmp_ptr[size_t(b)] = NemoChonkCuda::SuperStageCache::alloc_fast_pinned(buf_b, tmp_thp[size_t(b)]);
                        if (!tmp_ptr[size_t(b)]) { ok = false; break; }
                        cudaEvent_t ev = nullptr;
                        if (cudaEventCreateWithFlags(&ev, cudaEventBlockingSync | cudaEventDisableTiming) != cudaSuccess) {
                            (void)cudaGetLastError();
                            ok = false;
                            break;
                        }
                        tmp_ev[size_t(b)].reset(ev);
                    }
                    if (ok) {
                        for (int b = 0; b < 2; ++b) {
                            if (cache.nvme_thp[size_t(b)]) NemoChonkCuda::SuperStageCache::free_fast_pinned(cache.nvme[size_t(b)], true);
                            else cache.nvme_mem[size_t(b)].reset();
                            cache.nvme_thp[size_t(b)] = tmp_thp[size_t(b)];
                            if (!tmp_thp[size_t(b)]) cache.nvme_mem[size_t(b)].reset(tmp_ptr[size_t(b)]);
                            cache.nvme[size_t(b)] = static_cast<char *>(tmp_ptr[size_t(b)]);
                            cache.nvme_ev[size_t(b)].reset(tmp_ev[size_t(b)].release());
                        }
                        cache.nvme_stride = stride;
                        cache.nvme_cap = cap;
                        break;
                    } else {
                        for (int b = 0; b < 2; ++b)
                            NemoChonkCuda::SuperStageCache::free_fast_pinned(tmp_ptr[size_t(b)], tmp_thp[size_t(b)]);
                    }
                }
            }
            if (cache.nvme[0] && cache.nvme[1] && cache.nvme_stride >= stride && cache.nvme_cap >= scr_half) {
                for (int b = 0; b < 2; ++b) {
                    nvme_stage[size_t(b)] = cache.nvme[size_t(b)];
                    nvme_h2d_ev[size_t(b)] = cache.nvme_ev[size_t(b)].get();
                }
                nvme_slot_stride = cache.nvme_stride;
                nvme_wave_cap = cache.nvme_cap;
                nvme_stage_ready = true;
            }
        }

        if (want_cpu_stage && batch_cap > 0) {
            const size_t cap_asg = std::min<size_t>(size_t(batch_cap), 4096u);
            const size_t need_out = cap_asg * size_t(L) * sizeof(uint16_t);
            const size_t need_asg = cap_asg * sizeof(int);
            const bool reuse_lat = (W <= chunk && shared_pinned_cpu_x != nullptr);
            const size_t need_lat = reuse_lat ? 0u : size_t(W) * size_t(L) * sizeof(__half);
            bool ok = true;
            if (!reuse_lat && cache.cpu_lat_bytes < need_lat) {
                void * p = nullptr;
                if (cudaMallocHost(&p, need_lat) == cudaSuccess) {
                    cache.cpu_lat_mem.reset(p);
                    cache.cpu_lat = static_cast<__half *>(p);
                    cache.cpu_lat_bytes = need_lat;
                } else {
                    (void)cudaGetLastError();
                    ok = false;
                }
            }
            if (ok && cache.cpu_out_bytes < need_out) {
                void * p = nullptr;
                if (cudaMallocHost(&p, need_out) == cudaSuccess) {
                    cache.cpu_out_mem.reset(p);
                    cache.cpu_out = static_cast<uint16_t *>(p);
                    cache.cpu_out_bytes = need_out;
                } else {
                    (void)cudaGetLastError();
                    ok = false;
                }
            }
            if (ok && cache.cpu_asg_bytes < need_asg) {
                void * p = nullptr;
                if (cudaMallocHost(&p, need_asg) == cudaSuccess) {
                    cache.cpu_asg_mem.reset(p);
                    cache.cpu_asg = static_cast<int *>(p);
                    cache.cpu_asg_bytes = need_asg;
                } else {
                    (void)cudaGetLastError();
                    ok = false;
                }
            }
            if (ok && !cache.cpu_out_ev) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventBlockingSync | cudaEventDisableTiming) == cudaSuccess) {
                    cache.cpu_out_ev.reset(ev);
                } else {
                    (void)cudaGetLastError();
                    ok = false;
                }
            }
            if (ok && cache.cpu_out && cache.cpu_asg && cache.cpu_out_ev) {
                h_lat_h = reuse_lat ? shared_pinned_cpu_x : cache.cpu_lat;
                h_cpu_out = cache.cpu_out;
                h_cpu_asg = cache.cpu_asg;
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
                temp_dequant = static_cast<__half *>(p_dq);
                temp_dequant_bytes = dq_b;
                dequant_half = temp_dequant;
                dequant_half_elems = dq_elems;
                temp_ext_scr_mem.reset(p_scr);
                bank->attach_external_transient_scratch(p_scr, full_scr_b, ext_slots);
                attached_scratch = true;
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
                temp_dequant = static_cast<__half *>(p_dq);
                temp_dequant_bytes = alloc_b;
                if (enable_dq) {
                    dequant_half = temp_dequant;
                    dequant_half_elems = dq_elems;
                }
                if (want_ext_scr && ext_slots >= 2) {
                    bank->attach_external_transient_scratch(p_dq, alloc_b, ext_slots);
                    attached_scratch = true;
                    return enable_dq;  // aliased iff dequant_half also uses p_dq
                }
            } else {
                (void)cudaGetLastError();
            }
        }
        return false;
    }
};

}  // namespace nemochonk_detail
}  // namespace tqllm
