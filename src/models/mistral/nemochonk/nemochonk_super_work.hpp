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

inline NemoChonkAsyncAlloc try_alloc_async(size_t bytes, cudaStream_t stream) noexcept {
    void * p = nullptr;
    if (cudaMallocAsync(&p, bytes, stream) == cudaSuccess && p) {
        return NemoChonkAsyncAlloc(p, NemoChonkAsyncFree{stream});
    }
    (void)cudaGetLastError();
    if (cudaMalloc(&p, bytes) == cudaSuccess && p) {
        return NemoChonkAsyncAlloc(p, NemoChonkAsyncFree{nullptr});
    }
    (void)cudaGetLastError();
    return {};
}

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
    int batch_cap = 0;
    // Token-sorted scatter map for the deterministic expert-output merge, in stage->meta[buf] past the slice metadata:
    // sorted assignment ids at [0, n), their source rows at [batch_cap, batch_cap + n).
    int * sorted_scatter_map(int buf) const {
        return stage->meta[size_t(buf)].host.data() + size_t(n_expert_meta) + max_group_ints + 2u * size_t(batch_cap);
    }
    int n_expert_meta = 0;
    size_t max_group_ints = 0;

    float * h_host = nullptr;  // transient mmap/malloc [W, hc_mult, hidden] freed on super-window exit
    size_t h_host_bytes = 0;
    size_t stream_stride = 0;  // hc_mult * hidden floats per token row
    bool h_host_reg = false;   // true iff h_host is temporarily cudaHostRegister'd for this super-window
    cudaStream_t owner_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t d2h_stream = nullptr;
    NemoChonkCuda::SuperStageCache * stage = nullptr;  // the engine's pinned blocks, kept between prompts
    std::array<int, 2> h_out_woff{0, 0};
    std::array<int, 2> h_out_nw{0, 0};
    bool h_stage_ready = false;
    int * pinned_ids = nullptr;                   // borrowed from sw_cache [W, K]

    NemoChonkAsyncAlloc dev_arena_mem;     // single sub-allocated device arena for super-window work buffers

    __half * whole_lat_h = nullptr;
    float * whole_lat_acc = nullptr;
    float * whole_weights = nullptr;
    __half * d_batch_xh = nullptr;
    float * d_eye3 = nullptr;
    std::array<int *, 2> d_ids_stage{nullptr, nullptr};
    std::array<__half *, 2> d_lat_h_stage{nullptr, nullptr};
    std::array<CopyFence, 2> mpre_ready, mpre_d2h;
    bool async_mpre_d2h = false;
    std::array<int *, 4> d_counts{nullptr, nullptr, nullptr, nullptr};
    std::array<int *, 4> d_groups{nullptr, nullptr, nullptr, nullptr};
    std::array<int *, 4> d_gather_tok{nullptr, nullptr, nullptr, nullptr};
    std::array<int *, 4> d_scatter_asg{nullptr, nullptr, nullptr, nullptr};

    // stage->nvme is a double-buffered pinned host staging ring for 3-stage
    // async NVMe -> PCIe -> GPU super-window waves (up to max(scr_half, 24) experts per NVMe wave).
    size_t nvme_slot_stride = 0;
    int nvme_wave_cap = 0;
    bool nvme_stage_ready = false;

    // Concurrent CPU-lane prefill staging (borrowed from pinned_cpu_x / NemoChonkCuda::sw_cache).
    __half * h_lat_h = nullptr;
    size_t sw_cpu_cap = 0;

    // Optional temporary VRAM streams buffer when W > chunk fits safely in free VRAM (eliminates all PCIe
    // and host-RAM stream D2H/H2D bounce on medium incremental prefills).
    NemoChonkAsyncAlloc vram_streams_mem;
    float * vram_streams = nullptr;

    // Optional single-chunk alternate device streams buffer (34.6 MiB on Flash) when `!in_vram_streams`,
    // enabling full-duplex `copy_stream` H2D + `d2h_stream` D2H ping-pong overlapped with Pass-A GPU compute.
    NemoChonkAlloc streams_alt_mem;
    float * streams_alt = nullptr;
    std::array<CopyFence, 2> dev_h2d, dev_comp, dev_d2h;  // the slot's streams are uploaded / computed / saved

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

    // Optional per-window shared FITQ 2.0 A8 activation buffer [W, L] quantized once in Pass A from FP32 lat_p
    // and consumed across all Pass B `up` slices via shared_row_map (10x less A8 quant + zero gather_rows_h).
    NemoChonkAsyncAlloc whole_a8_mem;
    A8Act whole_a8{};

    // Optional per-layer dense dequant cache (Pass A & Finalize only): dequantizes each EXL3/IQ/K-quant dense
    // weight once per layer instead of repeating per sub-chunk. Uses synchronous dedicated VRAM when surplus
    // headroom above the full decode reserve fits the peak layer, or aliases MixedExpertCache's idle transient
    // scratch during Pass A (0 extra VRAM, zero CUDA mempool retention).
    NemoChonkAlloc layer_dq_mem;
    NemoChonkCuda::LayerDqCache layer_dq{};

    void settle_fences() noexcept {
        if (stage) stage->settle();
        for (int b = 0; b < 2; ++b) {
            dev_h2d[size_t(b)].settle();
            dev_comp[size_t(b)].settle();
            dev_d2h[size_t(b)].settle();
            mpre_ready[size_t(b)].settle();
            mpre_d2h[size_t(b)].settle();
        }
    }

    void drain_between_passes() {
        if (copy_stream && copy_stream != owner_stream)
            nemochonk_check(cudaStreamSynchronize(copy_stream), "draining super-window copy stream");
        if (d2h_stream && d2h_stream != owner_stream && d2h_stream != copy_stream)
            nemochonk_check(cudaStreamSynchronize(d2h_stream), "draining super-window d2h stream");
        settle_fences();
    }

    CopyFence & h2d_fence(size_t slot) { return h_host_reg ? dev_h2d[slot] : stage->h_in[slot].copied; }
    CopyFence & d2h_fence(size_t slot) { return h_host_reg ? dev_d2h[slot] : stage->h_out[slot].copied; }

    void finish_h_out_slot(size_t b, const char * what) {
        auto & out = stage->h_out[b];
        if (!out.copied.busy()) return;
        out.copied.wait(what);
        std::memcpy(h_host + size_t(h_out_woff[b]) * stream_stride,
                    out.host.data(),
                    size_t(h_out_nw[b]) * stream_stride * sizeof(float));
    }

    void flush_h_out() {
        // When h_host is page-locked (h_host_reg), GPU-side events order copy_stream after d2h_stream with zero host sync.
        if (h_host_reg || !h_stage_ready) return;
        for (int b = 0; b < 2; ++b) finish_h_out_slot(size_t(b), "waiting for super-window stream D2H staging");
    }

    void upload_h_sub(float * dst_dev, int woff, int nw, int slot_idx) {
        const size_t bytes = size_t(nw) * stream_stride * sizeof(float);
        if (!h_stage_ready) {
            nemochonk_check(cudaMemcpyAsync(dst_dev, h_host + size_t(woff) * stream_stride, bytes,
                                            cudaMemcpyHostToDevice, owner_stream),
                            "uploading super-window streams");
            return;
        }
        auto & in = stage->h_in[size_t(slot_idx & 1)];
        in.copied.wait("nemochonk: super-window stream upload");
        std::memcpy(in.host.data(), h_host + size_t(woff) * stream_stride, bytes);
        nemochonk_check(cudaMemcpyAsync(dst_dev, in.host.data(), bytes, cudaMemcpyHostToDevice, owner_stream),
                        "uploading super-window streams");
        in.copied.record(owner_stream, "nemochonk: super-window stream upload");
    }

    void save_h_sub(const float * src_streams, int dst_woff, int nw, int slot_idx, int src_tok_off = 0) {
        const size_t bytes = size_t(nw) * stream_stride * sizeof(float);
        const float * src_dev = src_streams + size_t(src_tok_off) * stream_stride;
        if (!h_stage_ready) {
            nemochonk_check(cudaMemcpyAsync(h_host + size_t(dst_woff) * stream_stride, src_dev, bytes,
                                            cudaMemcpyDeviceToHost, owner_stream),
                            "saving super-window streams");
            return;
        }
        const size_t b = size_t(slot_idx & 1);
        finish_h_out_slot(b, "waiting for prior super-window stream D2H staging");
        nemochonk_check(cudaMemcpyAsync(stage->h_out[b].host.data(), src_dev, bytes,
                                        cudaMemcpyDeviceToHost, owner_stream),
                        "saving super-window streams");
        stage->h_out[b].copied.record(owner_stream, "nemochonk: super-window stream save");
        h_out_woff[b] = dst_woff;
        h_out_nw[b] = nw;
    }

    void stage_h2d(float * const async_dev_s[2], const std::vector<std::pair<int, int>> & subs,
                   int target_wi, bool wait_d2h) {
        const size_t slot = size_t(target_wi & 1);
        const int woff_t = subs[size_t(target_wi)].first;
        const int nw_t = subs[size_t(target_wi)].second;
        const size_t bytes = size_t(nw_t) * stream_stride * sizeof(float);
        const float * src_host = h_host + size_t(woff_t) * stream_stride;
        if (!h_host_reg) {
            auto & in = stage->h_in[slot];
            in.copied.wait("nemochonk: super-window stream upload");
            std::memcpy(in.host.data(), src_host, bytes);
            src_host = in.host.data();
        }
        if (target_wi < 2 || wait_d2h) {
            if (d2h_stream != copy_stream)
                d2h_fence(slot).before(copy_stream, "nemochonk: stream save before upload");
        } else {
            dev_comp[slot].before(copy_stream, "nemochonk: stream compute before upload");
        }
        nemochonk_check(cudaMemcpyAsync(async_dev_s[slot], src_host, bytes,
                                        cudaMemcpyHostToDevice, copy_stream),
                        "async uploading super-window streams");
        h2d_fence(slot).record(copy_stream, "nemochonk: super-window stream upload");
    }

    // Caller must have recorded `dev_comp[slot]` on `owner_stream` after writing `src_dev`.
    void save_async_h_sub(const float * src_dev, size_t slot, int woff, int nw) {
        const size_t bytes = size_t(nw) * stream_stride * sizeof(float);
        float * dst_host = h_host + size_t(woff) * stream_stride;
        if (!h_host_reg) {
            finish_h_out_slot(slot, "waiting for async super-window stream D2H stage");
            dst_host = stage->h_out[slot].host.data();
            h_out_woff[slot] = woff;
            h_out_nw[slot] = nw;
        }
        dev_comp[slot].before(d2h_stream, "nemochonk: super-window stream compute before its save");
        nemochonk_check(cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost, d2h_stream),
                        "async saving super-window streams");
        d2h_fence(slot).record(d2h_stream, "nemochonk: super-window stream save");
    }

    ~NemoChonkSuperWork() noexcept {
        settle_fences();
        if (copy_stream && copy_stream != owner_stream) (void)cudaStreamSynchronize(copy_stream);
        if (d2h_stream && d2h_stream != owner_stream && d2h_stream != copy_stream)
            (void)cudaStreamSynchronize(d2h_stream);
        // Enqueue stream-ordered cudaFreeAsync before syncing owner_stream so cudaMemPoolTrimTo / plan_slots()
        // immediately see 0 in-use async pool blocks on exit instead of deferred frees after the sync.
        const bool had_async = (dev_arena_mem || vram_streams_mem || whole_a8_mem);
        whole_a8_mem.reset();
        vram_streams_mem.reset();
        dev_arena_mem.reset();
        if ((had_async || h_host != nullptr || std::uncaught_exceptions() > 0) && owner_stream) {
            (void)cudaStreamSynchronize(owner_stream);
        }
        if (h_host_reg && h_host) {
            (void)cudaHostUnregister(h_host);
            (void)cudaGetLastError();
            h_host_reg = false;
        }
        if (h_host) {
#if defined(__linux__)
            host_munmap_chunk(h_host, h_host_bytes);
#else
            std::free(h_host);
#endif
            h_host = nullptr;
            h_host_bytes = 0;
        }
    }

    void allocate(int tokens, int chunk, int H, int S, int L, int E, int K, cudaStream_t stream,
                  cudaStream_t async_copy_stream, cudaStream_t async_d2h_stream,
                  NemoChonkCuda::SuperStageCache & cache,
                  int scr_half, size_t max_expert_slot_bytes,
                  bool in_vram_streams, bool want_cpu_stage, __half * shared_pinned_cpu_x,
                  int n_subs, bool allow_streams_alt = false, int local_ranks = 1,
                  const WeightFormat * all_a8_wf = nullptr, size_t alt_need_pad = 0, size_t shared_floor = 0) {
        const int W = tokens;
        owner_stream = stream;
        this->stage = &cache;
        copy_stream = async_copy_stream;
        d2h_stream = async_d2h_stream;
        stream_stride = size_t(S) * size_t(H);
        const int eff_chunk = std::min(chunk, W);
        batch_cap = eff_chunk * K;
        max_group_ints = size_t(E) * size_t(eff_chunk);
        n_expert_meta = E;

        if (!in_vram_streams) {
            const size_t raw_h_bytes = size_t(W) * size_t(S) * size_t(H) * sizeof(float);
#if defined(__linux__)
            size_t mapped_b = 0;
            void * mp = host_mmap_chunk(raw_h_bytes, /*align_2m=*/false, mapped_b);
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
                const size_t stage_elems = stage_bytes / sizeof(float);
                h_stage_ready = true;
                for (int b = 0; b < 2 && h_stage_ready; ++b)
                    h_stage_ready = cache.h_in[size_t(b)].try_take(stage_elems) && cache.h_out[size_t(b)].try_take(stage_elems);
                if (!h_stage_ready)
                    for (int b = 0; b < 2; ++b) { cache.h_in[size_t(b)].reset(); cache.h_out[size_t(b)].reset(); }
            }
        }

        pinned_ids = cache.pinned_ids.reserve(size_t(W) * size_t(K), "nemochonk: allocating super-window pinned routed IDs");

        if (want_cpu_stage && batch_cap > 0) {
            const size_t total_asg = size_t(W) * size_t(K);
            const size_t cap_asg = std::min<size_t>(total_asg, 16384u);
            const size_t need_out = cap_asg * size_t(L);
            const bool reuse_lat = (W <= chunk && shared_pinned_cpu_x != nullptr);
            const size_t need_lat = reuse_lat ? 0u : size_t(W) * size_t(L);
            const size_t add_b =
                (cache.cpu_lat.size() >= need_lat ? 0u : need_lat * sizeof(__half)) +
                (cache.cpu_out.host.size() >= need_out ? 0u : need_out * sizeof(uint16_t)) +
                (cache.cpu_asg.size() >= cap_asg ? 0u : cap_asg * sizeof(int));
            // Include compact async_x_f32_ headroom (<= cap_asg * L * 4 B) and scale by local_ranks on multi-GPU
            // splits so concurrent rank allocations stay cleanly above the 512 MiB host RAM spare.
            const size_t f32_headroom =
                (cache.cpu_out.host.size() >= need_out) ? 0u : (std::min(size_t(W), cap_asg) * size_t(L) * sizeof(float));
            const size_t need_host = (add_b + f32_headroom) * size_t(std::max(1, local_ranks));
            constexpr size_t kSwCpuHostSpare = size_t(512) << 20;
            const bool host_ok = (add_b == 0u) || (host_available_ram_bytes() >= need_host + std::max(kSwCpuHostSpare, shared_floor));
            if (host_ok && (reuse_lat || cache.cpu_lat.try_reserve(need_lat)) &&
                cache.cpu_out.try_take(need_out) && cache.cpu_asg.try_reserve(cap_asg)) {
                h_lat_h = reuse_lat ? shared_pinned_cpu_x : cache.cpu_lat.data();
                sw_cpu_cap = cap_asg;
            }
        }

        auto align256 = [](size_t b) noexcept { return (b + 255u) & ~size_t(255u); };
        // + 2 * batch_cap: the token-sorted scatter map (sorted assignment, source row) of sorted_scatter_map()
        const size_t meta_ints = size_t(nemochonk_super_meta_ints(E, eff_chunk, K));
        const bool arena_a8 = (all_a8_wf != nullptr && all_a8_wf->a8_act_bytes(L, W) > 0);
        const size_t sz_whole_a8 = arena_a8 ? align256(all_a8_wf->a8_act_bytes(L, W)) : 0u;
        const size_t sz_lat_h = arena_a8 ? 0u : align256(size_t(W) * size_t(L) * sizeof(__half));
        const size_t sz_lat_acc = align256(size_t(W) * size_t(L) * sizeof(float));
        const size_t sz_weights = align256(size_t(W) * size_t(K) * sizeof(float));
        const size_t sz_batch_xh = arena_a8 ? 0u : align256(size_t(batch_cap) * size_t(L) * sizeof(__half));
        const size_t sz_eye3 = align256(9u * sizeof(float));
        const size_t sz_cnt = align256(size_t(E) * sizeof(int));
        const size_t sz_grp = align256(max_group_ints * sizeof(int));
        const size_t sz_map = align256(size_t(batch_cap) * sizeof(int));
        const int mpre_slots = (n_subs >= 2) ? 2 : 1;
        const bool want_async_mpre = (d2h_stream != nullptr && d2h_stream != stream);
        if (want_async_mpre) {
            bool ev_ok = true;
            for (int b = 0; b < mpre_slots && ev_ok; ++b)
                ev_ok = mpre_ready[size_t(b)].try_create() && mpre_d2h[size_t(b)].try_create();
            async_mpre_d2h = ev_ok;
        }
        const int lat_stage_slots = (arena_a8 && sw_cpu_cap > 0) ? (async_mpre_d2h ? mpre_slots : 1) : 0;
        const size_t sz_ids_stage = async_mpre_d2h ? align256(size_t(eff_chunk) * size_t(K) * sizeof(int)) : 0u;
        const size_t sz_lat_stage = (lat_stage_slots > 0)
                                        ? align256(size_t(eff_chunk) * size_t(L) * sizeof(__half))
                                        : 0u;
        const size_t arena_bytes =
            sz_whole_a8 + sz_lat_h + sz_lat_acc + sz_weights + sz_batch_xh + sz_eye3 +
            size_t(mpre_slots) * sz_ids_stage + size_t(lat_stage_slots) * sz_lat_stage +
            4u * (sz_cnt + sz_grp + 2u * sz_map);
        {
            dev_arena_mem = try_alloc_async(arena_bytes, stream);
            if (!dev_arena_mem) {
                throw std::runtime_error("allocating super-window device arena: out of memory");
            }
            char * cur_p = static_cast<char *>(dev_arena_mem.get());
            auto take = [&](size_t b) noexcept { char * p = cur_p; cur_p += b; return p; };
            if (arena_a8) {
                whole_a8 = all_a8_wf->a8_act_view(take(sz_whole_a8), L, W);
            } else {
                whole_lat_h = reinterpret_cast<__half *>(take(sz_lat_h));
            }
            whole_lat_acc = reinterpret_cast<float *>(take(sz_lat_acc));
            whole_weights = reinterpret_cast<float *>(take(sz_weights));
            if (sz_batch_xh > 0) d_batch_xh = reinterpret_cast<__half *>(take(sz_batch_xh));
            d_eye3 = reinterpret_cast<float *>(take(sz_eye3));
            for (int b = 0; b < mpre_slots; ++b) {
                if (sz_ids_stage > 0) d_ids_stage[size_t(b)] = reinterpret_cast<int *>(take(sz_ids_stage));
            }
            for (int b = 0; b < lat_stage_slots; ++b) {
                d_lat_h_stage[size_t(b)] = reinterpret_cast<__half *>(take(sz_lat_stage));
            }
            static constexpr float kEye3[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
            nemochonk_check(cudaMemcpyAsync(d_eye3, kEye3, sizeof(kEye3), cudaMemcpyHostToDevice, stream),
                            "uploading super-window identity mix");
            for (int b = 0; b < 4; ++b) {
                (void)cache.meta[size_t(b)].take(meta_ints, "nemochonk: allocating super-window pinned metadata");
                d_counts[size_t(b)] = reinterpret_cast<int *>(take(sz_cnt));
                d_groups[size_t(b)] = reinterpret_cast<int *>(take(sz_grp));
                d_gather_tok[size_t(b)] = reinterpret_cast<int *>(take(sz_map));
                d_scatter_asg[size_t(b)] = reinterpret_cast<int *>(take(sz_map));
            }
        }

        // Allocate optional streams_alt only after the mandatory device arena has been reserved.
        if (!in_vram_streams && (h_host_reg || h_stage_ready) && allow_streams_alt && n_subs >= 2) {
            const size_t stage_bytes = size_t(chunk) * size_t(S) * size_t(H) * sizeof(float);
            const size_t free_after_arena = device_free_bytes();
            if (free_after_arena > alt_need_pad && free_after_arena - alt_need_pad > stage_bytes) {
                void * p_alt = nullptr;
                if (cudaMalloc(&p_alt, stage_bytes) == cudaSuccess && p_alt) {
                    NemoChonkAlloc tmp_alt(p_alt);
                    bool ev_ok = true;
                    for (int b = 0; b < 2 && ev_ok; ++b)
                        ev_ok = dev_h2d[size_t(b)].try_create() && dev_comp[size_t(b)].try_create() && dev_d2h[size_t(b)].try_create();
                    if (ev_ok) {
                        streams_alt_mem = std::move(tmp_alt);
                        streams_alt = static_cast<float *>(streams_alt_mem.get());
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
        }

        if (scr_half > 0 && max_expert_slot_bytes > 0) {
            const size_t stride = (max_expert_slot_bytes + 4095u) & ~size_t(4095u);
            const int target_wave = std::max(scr_half, 24);
            const uint64_t host_avail_tot = uint64_t(host_available_ram_bytes());
            const uint64_t avail_host_rank = host_avail_tot / uint64_t(std::max(1, local_ranks));
            int tried = -1;
            for (int cap : {target_wave, std::max(scr_half, target_wave / 2), scr_half}) {
                if (cap == tried) continue;
                tried = cap;
                if (cache.nvme_holds(cap, stride)) break;
                if (!nemochonk_super_nvme_ring_fits(cap, uint64_t(stride), avail_host_rank, host_avail_tot,
                                                    uint64_t(shared_floor))) {
                    continue;
                }
                if (try_take_all(cache.nvme, size_t(cap) * stride)) {  // else the ring of an earlier turn stays
                    cache.nvme_stride = stride;
                    cache.nvme_cap = cap;
                    break;
                }
            }
            if (cache.nvme_holds(scr_half, stride)) {
                nvme_slot_stride = cache.nvme_stride;
                nvme_wave_cap = cache.nvme_cap;
                nvme_stage_ready = true;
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
            return size_t(nemochonk_super_ext_scratch_bytes(slots, uint64_t(max_slot_b)));
        };
        const size_t avail = free_v > need_pad ? (free_v - need_pad) : 0u;
        int ext_slots = want_ext_scr ? sw_slots : 0;
        const size_t full_scr_b = want_ext_scr ? scr_bytes_for(ext_slots) : 0u;
        if (want_dq && want_ext_scr && dq_b < avail && full_scr_b < avail - dq_b) {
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
        if (want_dq && want_ext_scr && std::max(dq_b, full_scr_b) < avail) {
            alloc_b = std::max(dq_b, full_scr_b);
            enable_dq = true;
        } else if (want_dq && !want_ext_scr && dq_b < avail) {
            alloc_b = dq_b;
            enable_dq = true;
        }
        if (alloc_b == 0 && want_ext_scr) {
            const int sl = nemochonk_borrow_ext_scratch_slots(sw_slots, uint64_t(max_slot_b),
                                                              uint64_t(free_v), uint64_t(need_pad));
            if (sl >= 2) {
                alloc_b = scr_bytes_for(sl);
                ext_slots = sl;
                enable_dq = want_dq && (alloc_b >= dq_b);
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

    // Allocate optional per-window shared A8 buffer [tokens, cols] for FITQ 2.0 Pass A -> Pass B up reuse.
    void attach_whole_a8(const WeightFormat * wf, int tokens, int cols, size_t free_v, size_t need_pad,
                         cudaStream_t stream) {
        if (!wf || tokens <= 0 || cols <= 0) return;
        const size_t bytes = wf->a8_act_bytes(cols, tokens);
        if (bytes == 0 || free_v <= need_pad || (free_v - need_pad) < bytes) return;
        whole_a8_mem = try_alloc_async(bytes, stream);
        if (whole_a8_mem) whole_a8 = wf->a8_act_view(whole_a8_mem.get(), cols, tokens);
    }

    void attach_layer_dq(size_t max_layer_bytes, size_t free_v, size_t ded_pad,
                         MixedExpertCache * bank, const void * dequant_half_ptr,
                         size_t cap_override = std::numeric_limits<size_t>::max()) noexcept {
        const size_t want_max = std::min(max_layer_bytes, cap_override);
        if (want_max == 0) return;
        const size_t headroom = (free_v > ded_pad) ? (free_v - ded_pad) : 0u;
        void * bank_ptr = (bank && bank->transient_scratch_slots() >= 2) ? bank->transient_scratch_data() : nullptr;
        size_t bank_b = bank_ptr ? std::min(bank->transient_scratch_bytes(), cap_override) : 0u;
        if (bank_ptr == dequant_half_ptr) { bank_ptr = nullptr; bank_b = 0u; }
        const size_t bank_usable = NemoChonkCuda::LayerDqCache::aligned_usable_bytes(bank_ptr, bank_b);

        auto try_ded = [&](size_t bytes) noexcept -> bool {
            if (bytes == 0) return false;
            void * p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess || !p) {
                (void)cudaGetLastError();
                return false;
            }
            layer_dq_mem.reset(p);
            layer_dq.init(p, bytes, /*aliases=*/false);
            if (layer_dq.active()) return true;
            layer_dq_mem.reset();
            return false;
        };

        // Prefer zero-VRAM transient-scratch aliasing when it covers the full peak layer; else use synchronous
        // dedicated VRAM only when surplus headroom above the full decode reserve fits the peak layer; else fall
        // back to partial transient-scratch aliasing (0 extra VRAM) or partial synchronous dedicated VRAM.
        if (bank_usable >= want_max) {
            layer_dq.init(bank_ptr, bank_b, /*aliases=*/true);
            return;
        }
        if (headroom >= want_max && try_ded(want_max)) return;
        if (bank_usable > 0) {
            layer_dq.init(bank_ptr, bank_b, /*aliases=*/true);
            return;
        }
        constexpr size_t kMinDedicatedLayerDq = size_t(1) << 20;
        const size_t partial = std::min(want_max, headroom);
        if (partial >= kMinDedicatedLayerDq || (want_max < kMinDedicatedLayerDq && headroom >= want_max)) {
            (void)try_ded(partial);
        }
    }
};

struct LayerDqScope {
    NemoChonkCuda::LayerDqCache *& slot;
    NemoChonkCuda::LayerDqCache * cache = nullptr;
    MixedExpertCache * bank = nullptr;
    bool aliases = false;
    bool released = false;

    LayerDqScope(NemoChonkCuda::LayerDqCache *& slot_ref, NemoChonkCuda::LayerDqCache * c,
                 MixedExpertCache * bank_p, bool enable)
        : slot(slot_ref), cache(c), bank(bank_p),
          aliases(enable && c && c->active() && c->aliases_bank_scratch) {
        if (enable && c && c->active()) {
            if (aliases && bank) {
                bank->wait_transient_scratch(0);
                bank->wait_transient_scratch(1);
            }
            c->reset();
            slot = c;
        }
    }
    void end() {
        if (released) return;
        released = true;
        const bool wrote = slot && slot->off > 0;
        if (slot) { slot->reset(); slot = nullptr; }
        if (aliases && bank && wrote) {
            bank->release_transient_scratch(0);
            bank->release_transient_scratch(1);
        }
    }
    ~LayerDqScope() noexcept {
        if (released) return;
        released = true;
        const bool wrote = slot && slot->off > 0;
        if (slot) { slot->reset(); slot = nullptr; }
        if (aliases && bank && wrote) {
            try { bank->release_transient_scratch(0); } catch (...) {}
            try { bank->release_transient_scratch(1); } catch (...) {}
        }
    }
};

}  // namespace nemochonk_detail
}  // namespace tqllm
