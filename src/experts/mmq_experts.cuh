#pragma once
// mmq_experts.cu split for build parallelism (AGENTS.md rule 12): the MMQ launch templates, instantiated per weight type
// in mmq_experts_{iq1_q8,iq2,iq2xs,iq3,iq4,k2,k3,k4,k6}.cu (32 mul_mat_q kernels per type); mmq_experts.cu keeps the
// activation quantiser, the format switch and the warm-up list. tq_u4h / tq_grp are per-file __constant__ copies: each type file sets its own.
// Prefill expert GEMMs on llama.cpp's MMQ kernel (vendored in third_party/ggml_mmq, MIT, see NOTICE there), reading
// tqLLM's expert banks in place: the tile loaders take our bank layout (codes + records, tiled or not), the columns are
// the layer-major pass's slot groups (counts / groups / cap), the activations are quantised once per input row (token or
// assignment) and gathered per tile, and the output is bf16 in the pass's [assignment][rows] buffers.
#define TQ_MMQ 1
#include "quant_kernels.cuh"
// ggml-impl.h defines static helpers this unit does not call (-Wunused-function from the host compiler)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "ggml_mmq/common.cuh"
#include "ggml_mmq/mmq.cuh"
#pragma GCC diagnostic pop

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace tqllm_cuda {
namespace {
struct DevInfo { int id = 0, cc = 0, nsm = 0; size_t smpbo = 0; };
const DevInfo & dev_info() {
    // Cache and 64-bit raised_mask below assume <= 64 GPUs per host; dev >= 64 (or query failure) falls back to slot 0.
    static thread_local DevInfo d[64];
    int id = 0;
    if (cudaGetDevice(&id) != cudaSuccess || id < 0 || id >= 64) { (void) cudaGetLastError(); id = 0; }
    if (!d[id].cc) {
        cudaDeviceProp p; cudaGetDeviceProperties(&p, id);
        d[id].id = id;
        d[id].cc = 100 * p.major + 10 * p.minor; d[id].nsm = p.multiProcessorCount; d[id].smpbo = p.sharedMemPerBlockOptin;
    }
    return d[id];
}

template <ggml_type type, int J, bool fallback>
void launch(const mmq_args & a, cudaStream_t s, bool pair_up = false) {
    const DevInfo & di = dev_info();
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, di.cc);
    const int nbytes_shared = int(mmq_get_nbytes_shared(config, di.cc));
    static std::atomic<uint64_t> raised_mask{0};
    const uint64_t bit = uint64_t(1) << unsigned(di.id);
    if ((raised_mask.load(std::memory_order_acquire) & bit) == 0) {
        cudaFuncSetAttribute(mul_mat_q<type, J, fallback>, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared);
        raised_mask.fetch_or(bit, std::memory_order_release);
    }
    const dim3 block_dims(32, config.nthreads / 32, 1);
    const int nty = int(pair_up ? (a.nrows_x + 63) / 64 : (a.nrows_x + config.I - 1) / config.I);
    const uint3 bpr = init_fastdiv_values(uint32_t(a.ncols_x / ggml_cuda_type_traits<type>::qk));
    const uint3 one = init_fastdiv_values(1), ntx_fd = one, nch = init_fastdiv_values(uint32_t(a.nchannels_y));
    // one block per (row tile, listed column tile): only tiles that hold columns are launched, no stream-k fixup
    const dim3 grid(unsigned(nty), unsigned(a.ncols_max), 1);
    mul_mat_q<type, J, fallback><<<grid, block_dims, nbytes_shared, s>>>(
        a.x, a.y, a.ids_dst, a.expert_bounds, a.dst, nullptr, nullptr, bpr, int(a.nrows_x), int(a.ncols_dst), int(a.stride_row_x),
        int(a.ncols_y), int(a.nrows_dst), one, nch, int(a.stride_channel_x), int(a.stride_channel_y), int(a.stride_channel_dst),
        one, one, 0, 0, 0, ntx_fd);
}

struct Plan { const int * counts_host; int slots; int2 * tiles_dev; int tiles_cap; int total_assigns = 0; bool pair_up = false; };

template <ggml_type type, bool fallback>
void switch_j(mmq_args a, const Plan & pl, cudaStream_t s) {
    const DevInfo & di = dev_info();
    int jb = 0; int64_t best = INT64_MAX;
    const bool dev_plan = (pl.counts_host == nullptr);
    const int avg = (dev_plan && pl.slots > 0) ? (pl.total_assigns + pl.slots - 1) / pl.slots : 0;
    for (int J = 8; J <= 128; J += 8) {
        if (pl.pair_up && (J < 48 || (J % 16) != 0)) continue;
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, di.cc);
        if (config.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(config, di.cc) > di.smpbo) continue;
        if (pl.pair_up && (config.I != 128 || config.nthreads != 256)) continue;
        int64_t cost = 0;  // padded columns, plus a tile's fixed cost (x tile loads, launch) as 32 columns
        if (dev_plan) cost = int64_t((avg + J - 1) / J) * (J + 32);
        else for (int z = 0; z < pl.slots; ++z) cost += int64_t((pl.counts_host[z] + J - 1) / J) * (J + 32);
        if (cost < best) { jb = J; best = cost; }
    }
    if (dev_plan) {
        if (pl.total_assigns <= 0 || pl.slots <= 0) return;
        const int tb = mmq_device_tiles_bound(pl.total_assigns, pl.slots, jb);
        if (tb <= 0) return;
        if (tb > pl.tiles_cap) throw std::runtime_error("mmq: device tile bound larger than buffer");
        mmq_build_tiles_device(a.expert_bounds, pl.slots, jb, pl.tiles_dev, tb, s);
        a.ncols_max = int64_t(tb);
    } else {
        int exact_tiles = 0;
        for (int z = 0; z < pl.slots; ++z) exact_tiles += (pl.counts_host[z] + jb - 1) / jb;
        if (exact_tiles == 0) return;
        if (exact_tiles > pl.tiles_cap) throw std::runtime_error("mmq: tile list larger than its buffer");
        mmq_build_tiles_device(a.expert_bounds, pl.slots, jb, pl.tiles_dev, exact_tiles, s);
        a.ncols_max = int64_t(exact_tiles);
    }
    switch (jb) {
#define TQ_J(j) case j: launch<type, j, fallback>(a, s, pl.pair_up); break;
        TQ_J(8) TQ_J(16) TQ_J(24) TQ_J(32) TQ_J(40) TQ_J(48) TQ_J(56) TQ_J(64)
        TQ_J(72) TQ_J(80) TQ_J(88) TQ_J(96) TQ_J(104) TQ_J(112) TQ_J(120) TQ_J(128)
#undef TQ_J
        default: throw std::runtime_error("mmq: no tile size");
    }
}

template <ggml_type type>
void run(const mmq_args & a, const Plan & pl, cudaStream_t s) {
    if (a.nrows_x % 128 == 0 && !pl.pair_up) switch_j<type, false>(a, pl, s);
    else if (a.nrows_x % 128 == 0 && pl.pair_up) switch_j<type, false>(a, pl, s);
    else switch_j<type, true>(a, pl, s);
}
}  // namespace

namespace {
template <ggml_type type, int J> void warm_one() {
    if constexpr (J <= 128) {
        cudaFuncAttributes a; cudaFuncGetAttributes(&a, mul_mat_q<type, J, false>);
        const DevInfo & di = dev_info();
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, false, di.cc);
        if (config.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(config, di.cc) <= di.smpbo)
            cudaFuncSetAttribute(mul_mat_q<type, J, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(mmq_get_nbytes_shared(config, di.cc)));
        warm_one<type, J + 8>();
    }
}
}  // namespace
namespace mmqx {
struct RunArgs { mmq_args a; const int * counts_host; int slots; int2 * tiles_dev; int tiles_cap; tq_u4h_desc du; tq_grp_desc dg; int total_assigns = 0; };
// one weight type: this file's tq_u4h / tq_grp, then the launch. Instantiated in that type's file only (TQ_MMQ_TYPE);
// mmq_experts.cu declares them extern (TQ_MMQ_EXTERN), so it compiles none of the mul_mat_q kernels itself.
template <ggml_type type> void run_type(const RunArgs & r, cudaStream_t s) {
    cudaMemcpyToSymbolAsync(tq_u4h, &r.du, sizeof r.du, 0, cudaMemcpyHostToDevice, s);
    cudaMemcpyToSymbolAsync(tq_grp, &r.dg, sizeof r.dg, 0, cudaMemcpyHostToDevice, s);
    run<type>(r.a, Plan{r.counts_host, r.slots, r.tiles_dev, r.tiles_cap, r.total_assigns, r.dg.pair_up != 0}, s);
}
template <ggml_type type> void warm_type() { warm_one<type, 8>(); }
}  // namespace mmqx
}  // namespace tqllm_cuda

#define TQ_MMQ_RUN(T) template void tqllm_cuda::mmqx::run_type<T>(const tqllm_cuda::mmqx::RunArgs &, cudaStream_t)
#define TQ_MMQ_WARM(T) template void tqllm_cuda::mmqx::warm_type<T>()
