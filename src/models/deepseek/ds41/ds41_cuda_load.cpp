#include "ds41_cuda_impl.hpp"
#include "ds41_dspark.hpp"
#include "ds41_fp4_kv.cuh"

#include "debug.hpp"
#include "dequant.hpp"
#include "fitq_v2.hpp"
#include "auto_drafter.hpp"
#include "device_caps.hpp"
#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "expert_bank_plan.hpp"
#include "host_pinned_chunk_cuda.hpp"
#include "host_tier_attach.hpp"
#include "host_tier_speeds.hpp"
#include "os_file.hpp"
#include "quant_kernels.cuh"
#include "sized_slots_gguf.hpp"
#include "stacked_experts.hpp"
#include "tp_comm.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <thread>
#include <tuple>

namespace tqllm {
namespace {

bool has_layer(const std::vector<int> &layers, int layer) {
    return std::find(layers.begin(), layers.end(), layer) != layers.end();
}

size_t elements(const GgufTensor &t) {
    return std::accumulate(t.ne.begin(), t.ne.end(), size_t(1), std::multiplies<>());
}

// Whether layer `layer` should dequantize all 3 routed projections to resident FP32 weights instead of banking them:
// - Always for layers composed exclusively of F32/MXFP4 with at least one F32 projection (exact / mixed fixtures).
// - For all-MXFP4 layers only when `!reference_quant` (exact/unquantized mode) or the dequantized layer is tiny
//   (<= 1 MiB, preserving small synthetic parity fixtures); production MXFP4 layers bank directly in MixedExpertCache.
bool use_float_expert_layer(const GgufFile &g, int layer, bool reference_quant) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    bool all_float_or_mxfp4 = true, any_f32 = false;
    size_t f32_bytes = 0;
    for (int p = 0; p < 3; ++p) {
        const auto it = g.tensors.find(prefix + kGlmExpertProjection[p]);
        if (it == g.tensors.end()) return false;
        const auto &t = it->second;
        all_float_or_mxfp4 = all_float_or_mxfp4 && (t.type == GGML_F32 || t.type == GGML_MXFP4);
        any_f32 = any_f32 || (t.type == GGML_F32);
        const size_t n = elements(t);
        const size_t b = n <= (std::numeric_limits<size_t>::max() / sizeof(float)) ? n * sizeof(float)
                                                                                   : std::numeric_limits<size_t>::max();
        f32_bytes = (b <= std::numeric_limits<size_t>::max() - f32_bytes) ? (f32_bytes + b)
                                                                          : std::numeric_limits<size_t>::max();
    }
    if (!all_float_or_mxfp4) return false;
    if (any_f32) return true;
    return !reference_quant || f32_bytes <= (size_t(1) << 20);
}

uint64_t ds41_gguf_tensor_bytes(const GgufFile &g) {
    uint64_t sum = 0;
    for (const auto &kv : g.tensors) sum += kv.second.bytes;
    return sum;
}

// Bytes of one expert in a bank; 0 for a type the routed path does not serve. Only the types with a tested decode
// matvec and prefill grouped GEMM are banked: another format may load and then fail on its first request.
size_t bank_slot_bytes(const GgufTensor &t) {
    const WeightFormat *wf = nullptr;
    size_t st = 0, ax = 0;
    return expert_proj_layout(t, wf, st, ax) ? (st + ax) : 0;
}

}  // namespace

void ds41_check(cudaError_t status, const char *what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("deepseek41: ") + what + ": " + cudaGetErrorString(status));
}

void Ds41Kv::init(KvMemory &mem, int layers, int rows, size_t key, size_t value) {
    pool = std::make_unique<KvPool>(mem, KvGeometry{layers, key, value, rows}, 1, 0);
    store = kv_store_policy("flat")->make(*pool, rows);
    if (!store->reserve(rows)) throw std::runtime_error("deepseek41: could not reserve flat KV");
}

void *Ds41Cuda::allocate(size_t bytes) {
    if (!bytes) return nullptr;
    void *ptr = nullptr;
    ds41_check(cudaMalloc(&ptr, bytes), "allocating CUDA memory");
    Ds41Allocation owned(ptr);
    memory.push_back(std::move(owned));
    return ptr;
}

void *Ds41Cuda::allocate_host(size_t bytes) {
    if (!bytes) return nullptr;
    void *ptr = nullptr;
    ds41_check(cudaMallocHost(&ptr, bytes), "allocating pinned host memory");
    Ds41HostAllocation owned(ptr);
    host_memory.push_back(std::move(owned));
    return ptr;
}

const void *Ds41Cuda::upload(const void *src, size_t bytes) {
    void *ptr = allocate(bytes);
    ds41_check(cudaMemcpyAsync(ptr, src, bytes, cudaMemcpyHostToDevice, s()), "uploading weights");
    // Loaders can release the host buffer as soon as upload returns.
    ds41_check(cudaStreamSynchronize(s()), "waiting for weight upload");
    return ptr;
}

Ds41Cuda::Ds41Cuda(const GgufFile &g, Ds41Config config, uint32_t ctx, LayerRange range,
                   std::shared_ptr<TpComm> comm, size_t expert_budget, bool quant, size_t keep_free, bool reuse,
                   size_t shared_host_avail, const std::string &draft_model, bool dspark_cpu_experts,
                   int prefill_int8)
    : cfg(std::move(config)), capacity(ctx), lo(int(range.lo)), hi(int(range.hi)),
      tp(std::move(comm)), reference_quant(quant), prompt_reuse(reuse),
      compact_ckv(quant && (cfg.head_dim % 32 == 0) && (cfg.indexer_head_dim % 32 == 0)),
      prefill_int8_opt(prefill_int8),
      swa_row_bytes(compact_ckv ? size_t(cfg.head_dim) * sizeof(__half) : size_t(cfg.head_dim) * sizeof(float)),
      ckv_row_bytes(compact_ckv ? tqllm_cuda::ds41_fp4_row_bytes(cfg.head_dim, 16) : size_t(cfg.head_dim) * sizeof(float)),
      ik_row_bytes(compact_ckv ? tqllm_cuda::ds41_fp4_row_bytes(cfg.indexer_head_dim, 32)
                               : size_t(cfg.indexer_head_dim) * sizeof(float)),
      chunk(int(std::min<uint32_t>(ctx, kDs41Chunk))),
      // The window for the first query must survive bulk writes for the rest of the chunk, plus slack for prefix reuse.
      ring_rows(ds41_swa_ring_rows(ctx, cfg.sliding_window, chunk, reuse)),
      max_compressed(std::any_of(cfg.compress_ratios.begin(), cfg.compress_ratios.end(),
                                [](int ratio) { return ratio == 1; }) ? int(ctx) : int(ctx / 2)),
      block_stride(cfg.candidate_block_size > 0 && max_compressed > 0
                       ? int((size_t(max_compressed) - 1) / size_t(cfg.candidate_block_size) + 1)
                       : 0),
      incoming(ds41_cut(cfg, lo)), outgoing(ds41_cut(cfg, hi)),
      index_group(std::min(chunk, kDs41IndexGroup)),
      sm_count(std::max(1, device_caps().sm_count)),
      attn_splits(ds41_attn_splits(
          cfg.n_heads, sm_count,
          ds41_tc_attn_eligible(compact_ckv, cfg.head_dim, cfg.n_heads, cfg.sliding_window, ring_rows,
                                has_mma_m16n8() || has_bf16()))) {
    eos_id = uint32_t(g.num("tokenizer.ggml.eos_token_id", 1));
    if (eos_id >= vocab()) throw std::invalid_argument("deepseek41: invalid EOS token");
    default_suffix_draft = ds41_parse_suffix_draft_env(std::getenv("TQLLM_DS41_SUFFIX_DRAFT"));
    ngram_draft = ds41_parse_ngram_draft_env(std::getenv("TQLLM_DS41_DRAFT"));
    dspark_conf_env = ds41_parse_dspark_conf_env(std::getenv("TQLLM_DS41_DSPARK_CONF"));
    dspark_probe_log = debug_on("ds41_dspark_probe");
    std::unique_ptr<GgufFile> dspark_file;
    Ds41DsparkConfig dspark_cfg{};
    if (!draft_model.empty() && hi == cfg.n_layer) {
        dspark_file = std::make_unique<GgufFile>(ds41_open_dspark(draft_model));
        dspark_cfg = ds41_parse_dspark_config(*dspark_file, cfg);
        for (int tl : dspark_cfg.target_layers) {
            if (tl < lo || tl >= hi)
                throw std::invalid_argument(
                    "deepseek41 dspark: all target_layers must reside on the last split rank (adjust --split-at)");
        }
        dspark_max_slots = dspark_cfg.max_slots();
        cluster_dspark_ring_cap = ds41_dspark_ring_cap(dspark_cfg.sliding_window);
    }
    if (tp && tp->world() > 1) {
        struct DraftSync {
            int32_t suffix_draft;
            int32_t ngram_flag;
            int32_t conf_ppm;
            int32_t dspark_slots;
            int32_t dspark_ring_cap;
        };
        const int32_t conf_ppm = dspark_conf_env < 0.0f ? -1 : int32_t(std::lround(double(dspark_conf_env) * 1e6));
        const DraftSync mine{int32_t(default_suffix_draft), ngram_draft ? 1 : 0, conf_ppm,
                             int32_t(dspark_max_slots), int32_t(cluster_dspark_ring_cap)};
        std::vector<DraftSync> all(static_cast<size_t>(tp->world()));
        tp->ctl_all_gather(&mine, all.data(), sizeof mine);
        for (int r = 0; r < tp->world(); ++r) {
            if (all[size_t(r)].suffix_draft != mine.suffix_draft)
                throw std::invalid_argument(
                    "deepseek41: all layer-split ranks must use the same TQLLM_DS41_SUFFIX_DRAFT");
            if (all[size_t(r)].ngram_flag != mine.ngram_flag)
                throw std::invalid_argument(
                    "deepseek41: all layer-split ranks must use the same TQLLM_DS41_DRAFT");
            if (all[size_t(r)].conf_ppm != mine.conf_ppm)
                throw std::invalid_argument(
                    "deepseek41: all layer-split ranks must use the same TQLLM_DS41_DSPARK_CONF");
        }
        dspark_max_slots = all[size_t(tp->world() - 1)].dspark_slots;
        cluster_dspark_ring_cap = all[size_t(tp->world() - 1)].dspark_ring_cap;
    }
    initial_host_avail = shared_host_avail ? shared_host_avail : host_available_ram_bytes();
    // Opt into DS41 T=1 vector-dot / MT=2 grouped matvec for IQ2_XXS (8) and IQ1_S (11); RAII restores on destruction.
    expert_mt_guard.enable();
    auto make_stream = [](auto &owner, const char *what) {
        cudaStream_t st = nullptr;
        ds41_check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), what);
        owner.reset(st);
    };
    auto make_event = [](auto &owner, const char *what) {
        cudaEvent_t ev = nullptr;
        ds41_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), what);
        owner.reset(ev);
    };
    make_stream(stream, "creating CUDA stream");
    make_stream(miss_stream, "creating expert miss CUDA stream");
    make_event(route_ev, "creating router CUDA event");
    make_event(cpu_x_ev, "creating CPU-lane input CUDA event");
    make_event(pos_ev, "creating decode position CUDA event");
    if (tp) {
        cudaEvent_t ev = nullptr;
        ds41_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming | cudaEventBlockingSync),
                   "creating blocking peer-wait CUDA event");
        peer_wait_ev.reset(ev);
    }
    cublasHandle_t new_blas = nullptr;
    if (cublasCreate(&new_blas) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("deepseek41: creating cuBLAS handle failed");
    blas.reset(new_blas);
    if (cublasSetStream(blas.get(), s()) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("deepseek41: binding cuBLAS stream failed");
    load_weights(g);
    if (tqllm::has_graph_side_branches() &&
        std::any_of(local.begin(), local.end(), [](const Ds41Layer &w) { return w.attn.raw_f32() || w.ffn.raw_f32(); })) {
        make_stream(mhc_stream, "creating mHC CUDA stream");
        make_event(mhc_ready, "creating mHC ready event");
        make_event(mhc_done, "creating mHC done event");
    }
    {
        GraphCachePolicy gpol{};
        gpol.disable_on_failure = true;
        GraphRunnerHooks ghooks{};
        if (mhc_stream) ghooks.aux_streams = {{mhc_stream.get(), -1}};
        ghooks.drain_streams = [this]() noexcept { return drain_streams(); };
        ghooks.on_fatal_drain = [this]() {
            unusable = true;
            if (tp) tp->shutdown();
        };
        ghooks.on_disable = [this]() { clear_decode_graphs(); };
        ghooks.tag = "deepseek41";
        layer_graph_runner.configure(gpol, std::move(ghooks));
    }
    allocate_state();
    decode_keep_free = std::max(keep_free, kDs41MinDecodeReserve);
    if (dspark_file) {
        if (!embedding.is_open()) embedding.open(g, "token_embd.weight");
        bool cpu_exp = dspark_cpu_experts;
        if (!cpu_exp && !tp) {
            const Ds41DsparkSplitInfo sinfo = ds41_dspark_split_info(*dspark_file);
            const size_t free_b = device_free_bytes();
            const uint64_t avail_after_reserve = free_b > decode_keep_free ? uint64_t(free_b - decode_keep_free) : 0;
            const uint64_t avail_for_target =
                avail_after_reserve > sinfo.vram_bytes ? (avail_after_reserve - sinfo.vram_bytes) : 0;
            const Ds41TargetVram target_vram = ds41_target_vram_bytes(g, cfg, ctx, reference_quant);
            int coherent = 0;
            {
                int dev = 0;
                if (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess)
                    coherent = 0;
            }
            const size_t min_blocks = size_t(std::max(cfg.n_experts_used * int(local.size()), 256));
            const uint64_t min_bytes = uint64_t(min_blocks) * target_vram.max_expert_slot_bytes;
            const uint64_t usable_tier_bytes = coherent ? 0u : ds41_effective_host_tier_bytes(
                uint64_t(initial_host_avail), uint64_t(host_ram_bytes()),
                target_vram.routed_expert_bytes, target_vram.routed_expert_bytes,
                /*local_ranks=*/1, /*world_ranks=*/1, min_bytes,
                read_host_tier_env("deepseek41"), is_wsl(),
                HostTierCpuExec::default_threads() > 0, uint64_t(engram.cache_bytes()),
                ds41_os_direct_io_supported());
            const bool model_exceeds_ram =
                host_ram_bytes() > 0 &&
                std::max(target_vram.routed_expert_bytes, target_vram.total_tensor_bytes) > uint64_t(host_ram_bytes());
            const bool target_cpu_lane = ds41_target_cpu_lane_effective(
                target_vram.cpu_lane_supported, target_vram.cpu_lane_tileable,
                target_vram.routed_expert_bytes, avail_for_target, usable_tier_bytes, model_exceeds_ram);
            cpu_exp = ds41_should_offload_dspark_experts(
                sinfo.cpu_offload_supported, sinfo.vram_bytes, sinfo.routed_expert_bytes,
                target_vram.routed_expert_bytes, avail_for_target, initial_host_avail,
                ds41_dspark_gpu_experts_supported(sinfo), target_cpu_lane, avail_for_target);
        }
        dspark = std::make_unique<Ds41Dspark>(*dspark_file, std::move(dspark_cfg), cfg, embedding,
                                              *kv_memory, reference_quant, s(), cpu_exp, &head.mat);
        dspark_file.reset();
    }
    setup_experts(g, expert_budget, keep_free);
    if (dspark && cpu_exec) dspark->set_shared_cpu_exec(cpu_exec.get());
    apply_dspark_conf(any_partial_experts, (!tp || tp->world() <= 1) && host_tier_plan.elastic_chunks <= 0,
                      has_fast_host_tier());
    plan_layer_major(keep_free);
    synchronize();
    route_trace.open(debug_cstr("ds41_route_trace"),
                     {cfg.n_layer, cfg.n_experts, cfg.n_experts_used, lo, hi, cfg.hidden, cfg.ff_exp},
                     tp ? tp->rank() : -1);
    cluster_route_trace_prefill = route_trace.prefill;
    if (tp && tp->world() > 1) {
        const int32_t mine_rt = cluster_route_trace_prefill ? 1 : 0;
        std::vector<int32_t> all_rt(size_t(tp->world()), 0);
        tp->ctl_all_gather(&mine_rt, all_rt.data(), sizeof mine_rt);
        for (int32_t v : all_rt) {
            if (v != 0) cluster_route_trace_prefill = true;
        }
    }
}

bool Ds41Cuda::drain_streams() noexcept {
    // A failed launch/record/wait can leave side streams outside the main stream's fence.
    const auto main = cudaStreamSynchronize(s());
    const auto side = mhc_stream ? cudaStreamSynchronize(mhc_stream.get()) : cudaSuccess;
    const auto miss = bank_miss_stream ? cudaStreamSynchronize(bank_miss_stream) : cudaSuccess;
    const auto sh2d = (super_pf_work && super_pf_work->h2d_stream)
                          ? cudaStreamSynchronize(super_pf_work->h2d_stream.get())
                          : cudaSuccess;
    const auto sd2h = (super_pf_work && super_pf_work->d2h_stream)
                          ? cudaStreamSynchronize(super_pf_work->d2h_stream.get())
                          : cudaSuccess;
    const bool drip = bank ? bank->quiesce_drip_noexcept() : true;
    if (main == cudaSuccess && side == cudaSuccess && miss == cudaSuccess &&
        sh2d == cudaSuccess && sd2h == cudaSuccess && drip)
        return true;
    std::fprintf(stderr,
                 "deepseek41: stream drain failed (main: %s, mHC: %s, miss: %s, super_h2d: %s, super_d2h: %s, drip: %s)\n",
                 cudaGetErrorString(main), cudaGetErrorString(side), cudaGetErrorString(miss),
                 cudaGetErrorString(sh2d), cudaGetErrorString(sd2h), drip ? "ok" : "error");
    return false;
}

Ds41Cuda::~Ds41Cuda() {
    drain_streams();
    pf_nvme_ring.reset();
    engram_prefetch.reset();
    if (dspark) dspark->set_shared_cpu_exec(nullptr);
    dspark.reset();
    gumbel_sampler.reset();
    cpu_exec.reset();
    decode_graphs.clear();
    i8_gemm.reset();
    blas.reset();
    if (bank) {
        if (host_tier_enabled_in_bank) {
            try { bank->set_host_tier(nullptr); } catch (...) {}
            host_tier_enabled_in_bank = false;
        }
        if (miss_stream) {
            try { bank->release_miss_stream(miss_stream.get()); } catch (...) {}
        }
    }
    if (host_tier) {
        (void) cudaDeviceSynchronize();
        host_tier_release_all_noexcept(*host_tier, host_tier_chunks);
    }
}

void Ds41Cuda::TiledExpertsGuard::set(bool v) {
    if (active && on == v) return;
    if (active) {
        tqllm_cuda::release_tiled_experts(on);
        active = false;
    }
    tqllm_cuda::acquire_tiled_experts(v);
    on = v;
    active = true;
}

Ds41Cuda::TiledExpertsGuard::~TiledExpertsGuard() {
    if (active) tqllm_cuda::release_tiled_experts(on);
}

void Ds41Cuda::ExpertMtGuard::enable() {
    if (active) return;
    tqllm_cuda::acquire_expert_mt(8, 2);
    tqllm_cuda::acquire_expert_mt(11, 2);
    active = true;
}

Ds41Cuda::ExpertMtGuard::~ExpertMtGuard() {
    if (active) {
        tqllm_cuda::release_expert_mt(8, 2);
        tqllm_cuda::release_expert_mt(11, 2);
    }
}

const float *ds41_load_vec_f32(const GgufFile &g, const std::string &name, const Upload &put) {
    const auto &t = g.tensors.at(name);
    const auto data = g.read(t);
    std::vector<float> decoded(elements(t));
    dequantize_host(t.type, data.data(), decoded.data(), decoded.size());
    return static_cast<const float *>(put(decoded.data(), decoded.size() * sizeof(float)));
}

Ds41Matrix ds41_load_matrix(const GgufFile &g, const std::string &name, int groups, bool allow_tile_dense,
                            const Upload &put, cudaStream_t stream, const char *err_prefix,
                            std::vector<char> *a8_key_out) {
    const auto &t = g.tensors.at(name);
    auto raw = g.read(t);
    const int cols = int(t.ne[0]);
    const int rows = int(elements(t) / size_t(cols));
    Ds41Matrix result;
    if (a8_key_out) a8_key_out->clear();
    if (t.type == GGML_F32) {
        result.mat = {put(raw.data(), raw.size()), GGML_F32, rows, cols};
    } else if (groups > 1 && gguf_is_fitq2_dense(t.type)) {
        const auto *format = weight_format(t.type);
        if (!format) throw std::runtime_error(std::string(err_prefix) + ": no CUDA weight format for " + name);
        if ((rows % groups) != 0)
            throw std::runtime_error(std::string(err_prefix) + ": grouped matrix rows not divisible by groups for " + name);
        const int per_group = rows / groups;
        if ((per_group % 128) != 0)
            throw std::runtime_error(std::string(err_prefix) + ": FITQ2 grouped matrix slice rows must be 128-aligned for " + name);
        result.groups.reserve(size_t(groups));
        for (int group = 0; group < groups; ++group) {
            auto part_raw = fitq::slice_fitq2_dense_rows(raw, uint32_t(group * per_group), uint32_t(per_group));
            Mat part = format->load(part_raw, per_group, cols, put, stream);
            if (!part.fmt || part.fmt->basis() != Basis::Plain)
                throw std::runtime_error(std::string(err_prefix) + ": unsupported CUDA weight layout for " + name);
            result.groups.push_back(part);
        }
        return result;
    } else {
        const auto *format = weight_format(t.type);
        if (!format) throw std::runtime_error(std::string(err_prefix) + ": no CUDA weight format for " + name);
        if (a8_key_out && groups == 1 && format->has_a8()) *a8_key_out = format->a8_input_key(raw.data(), raw.size());
        result.mat = format->load(raw, rows, cols, put, stream);
        if (!result.mat.fmt || result.mat.fmt->basis() != Basis::Plain)
            throw std::runtime_error(std::string(err_prefix) + ": unsupported CUDA weight layout for " + name);
        if (allow_tile_dense && groups == 1 && tqllm_cuda::dense_tiled_block_bytes(result.mat.fmt->u4h_id()) > 0)
            tile_dense(result.mat, stream);
    }
    if (groups > 1) {
        const int per_group = rows / groups;
        const Mat &m = result.mat;
        const size_t row = m.fmt ? m.fmt->row_bytes(cols) : size_t(cols) * sizeof(float);
        const size_t aux = m.fmt ? m.fmt->aux_row_bytes(cols) : 0;
        if (!row || (m.aux && !aux))
            throw std::runtime_error(std::string(err_prefix) + ": cannot slice grouped matrix " + name);
        for (int group = 0; group < groups; ++group) {
            Mat part = m;
            const size_t offset = size_t(group) * size_t(per_group);
            part.rows = per_group;
            part.p = static_cast<const char *>(m.p) + offset * row;
            if (m.aux) part.aux = static_cast<const char *>(m.aux) + offset * aux;
            result.groups.push_back(part);
        }
    }
    return result;
}

Ds41Matrix ds41_load_grouped_matrix(const GgufFile &g, const std::string &prefix, int groups, bool allow_tile_dense,
                                    const Upload &put, cudaStream_t stream, const char *err_prefix) {
    Ds41Matrix result;
    if (g.tensors.count(prefix + ".slice.0.weight")) {
        result.groups.reserve(size_t(groups));
        for (int grp = 0; grp < groups; ++grp) {
            result.groups.push_back(
                ds41_load_matrix(g, prefix + ".slice." + std::to_string(grp) + ".weight", 1, allow_tile_dense,
                                 put, stream, err_prefix).mat);
        }
        if (groups == 1) result.mat = result.groups.front();
    } else {
        result = ds41_load_matrix(g, prefix + ".weight", groups, allow_tile_dense, put, stream, err_prefix);
    }
    if (groups > 1 && result.groups.size() == size_t(groups) && result.groups[0].fmt)
        result.groups[0].fmt->warm_grouped_slices(result.groups.data(), groups);
    return result;
}

bool Ds41Cuda::has_fast_host_tier() const {
    if (!any_partial_experts) return true;
    if (!host_tier_enabled_in_bank || !host_tier_copy_back || !cpu_exec) return false;
    for (size_t ll = 0; ll < local.size(); ++ll) {
        if (!local[ll].float_experts[0].p && layer_slot_bytes[ll] > 0 && !cpu_lane_active(int(ll)))
            return false;
    }
    return true;
}

void Ds41Cuda::apply_dspark_conf(bool any_partial, bool log_threshold, bool fast_host_tier) {
    if (!dspark) return;
    dspark_policy.configure(any_partial, dspark_conf_env, fast_host_tier);
    dspark->set_policy(dspark_policy);
    if (log_threshold) {
        if (dspark_policy.is_auto()) {
            const char * mode_str = !any_partial
                ? "auto/full-VRAM"
                : (dspark_policy.is_fast_host_tier() ? "auto/host-tier-coexec" : "auto/partial-VRAM");
            std::fprintf(stderr, "deepseek41 dspark: survival policy slot0>=%.2f cum>=%.2f (%s)\n",
                         double(dspark_policy.slot0_threshold()), double(dspark_policy.active_threshold()),
                         mode_str);
        } else {
            std::fprintf(stderr, "deepseek41 dspark: confidence threshold = %.2f (explicit)\n",
                         double(dspark_policy.slot0_threshold()));
        }
    }
}

void Ds41Cuda::load_weights(const GgufFile &g) {
    const auto put = [this](const void *data, size_t bytes) { return upload(data, bytes); };
    auto vector = [&](const std::string &name) { return ds41_load_vec_f32(g, name, put); };
    auto matrix = [&](const std::string &name, int groups = 1) {
        return ds41_load_matrix(g, name, groups, /*allow_tile_dense=*/true, put, s(), "deepseek41");
    };
    if (lo == 0) embedding.open(g, "token_embd.weight");
    if (hi == cfg.n_layer) {
        head = matrix("output.weight");
        final_norm = vector("output_norm.weight");
    }
    if (std::any_of(cfg.engram_layers.begin(), cfg.engram_layers.end(), [&](int l) { return l >= lo && l < hi; })) {
        engram.open(g, "per_layer_token_embd.weight");
        engram_cache_bytes = ds41_plan_engram_cache_bytes(host_ram_bytes(), std::getenv("TQLLM_DS41_ENGRAM_CACHE_MB"));
        if (engram_cache_bytes > 0) {
            engram.set_cache_bytes(engram_cache_bytes);
            if (engram.cache_capacity_rows() > 0) {
                std::fprintf(stderr, "deepseek41: layers %d..%d, Engram row cache %zu rows (%.1f MiB)\n",
                             lo, hi - 1, engram.cache_capacity_rows(),
                             double(engram.cache_bytes()) / double(size_t(1) << 20));
            }
        }
    }

    for (int l = lo; l < hi; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto mhc = [&](const std::string &kind) {
            return Ds41Mhc{matrix(p + "hc_" + kind + "_fn.weight"), vector(p + kind + "_norm.weight"),
                           vector(p + "hc_" + kind + "_scale.weight"), vector(p + "hc_" + kind + "_base.weight")};
        };
        auto &w = local.emplace_back();
        w.attn = mhc("attn");
        w.ffn = mhc("ffn");
        w.qa = matrix(p + "attn_q_a.weight");
        w.qb = matrix(p + "attn_q_b.weight");
        w.kv = matrix(p + "attn_kv.weight");
        ds41_warm_pair(w.qa.mat, w.kv.mat);
        w.oa = ds41_load_grouped_matrix(g, p + "attn_output_a", cfg.o_groups, /*allow_tile_dense=*/true,
                                        put, s(), "deepseek41");
        w.ob = matrix(p + "attn_output_b.weight");
        w.qa_norm = vector(p + "attn_q_a_norm.weight");
        w.kv_norm = vector(p + "attn_kv_a_norm.weight");
        w.sinks = vector(p + "attn_sinks.weight");
        if (cfg.is_kv_source(l)) {
            w.compressor = matrix(p + "attn_compressor_kv.weight");
            if (cfg.compress_ratios[l] == 2) {
                w.compressor_gate = matrix(p + "attn_compressor_gate.weight");
                ds41_warm_pair(w.compressor.mat, w.compressor_gate.mat);
            }
            w.compressor_norm = vector(p + "attn_compressor_norm.weight");
            w.ik = matrix(p + "indexer.attn_k.weight");
            w.ik_norm = vector(p + "indexer.k_norm.weight");
        }
        if (cfg.is_topk_source(l)) {
            w.iq = matrix(p + "indexer.attn_q_b.weight");
            w.iw = matrix(p + "indexer.proj.weight");
        }
        if (cfg.engram_index(l) >= 0) {
            w.engram = matrix(p + "engram_kv.weight");
            w.engram_gate = vector(p + "engram_gate.weight");
        }
        w.router = matrix(p + "ffn_gate_inp.weight");
        w.router_bias = vector(p + "exp_probs_b.bias");
        if (cfg.n_expert_shared) {
            std::vector<char> sg_key, su_key;
            w.shared_gate = ds41_load_matrix(g, p + "ffn_gate_shexp.weight", 1, true, put, s(), "deepseek41", &sg_key);
            w.shared_up = ds41_load_matrix(g, p + "ffn_up_shexp.weight", 1, true, put, s(), "deepseek41", &su_key);
            w.shared_down = matrix(p + "ffn_down_shexp.weight");
            ds41_warm_pair(w.shared_gate.mat, w.shared_up.mat);
            shared_gate_a8_key.push_back(std::move(sg_key));
            shared_up_a8_key.push_back(std::move(su_key));
        }
    }
}

void Ds41Cuda::setup_experts(const GgufFile &g, size_t budget, size_t keep_free) {
    struct ExpertProj {
        const MappedGguf *map = nullptr;
        std::shared_ptr<os::ReadFile> raw_file;
        std::function<std::vector<char>(uint64_t)> make_slice;
        std::function<void(uint64_t, char *, size_t, bool)> read_slice_body;
        std::function<void(uint64_t, int, int, char *, size_t, bool)> read_slice_part;
        std::function<void(uint64_t, int, int, char *, size_t, char *, size_t, bool)> read_pair_slice_part;
        std::string name;
        uint32_t type = 0;
        const WeightFormat *wf = nullptr;
        int rows = 0, cols = 0;
        size_t stride = 0, aux_stride = 0, raw_bytes = 0, dst_off = 0;
        int tile_bpb = 0;
        std::shared_ptr<const std::vector<uint8_t>> slice_layouts;
        bool direct_slice_ok(bool tiled) const noexcept { return !aux_stride && !(tiled && tile_bpb > 0); }
    };
    std::vector<size_t> slot_bytes(local.size());
    std::vector<const WeightFormat *> exp_fmts(local.size(), nullptr);
    moe_a8_in_desc.assign(local.size(), Mat{});
    a8_exp_fmt = nullptr;
    const auto put_a8 = [this](const void *data, size_t bytes) { return upload(data, bytes); };
    std::map<std::string, const MappedGguf *> shard;
    std::map<std::string, std::shared_ptr<os::ReadFile>> shard_files;
    auto projs = std::make_shared<std::vector<std::array<ExpertProj, 3>>>(local.size());
    std::vector<std::tuple<const WeightFormat *, int, int, size_t>> warmed;
    bool any_mmq = false;
    bool all_banked_tileable = has_mma_m16n8() && (cfg.hidden % 128) == 0 && (cfg.ff_exp % 128) == 0;
    bool tier_ok = true;
    for (int l = lo; l < hi; ++l) {
        const int ll = l - lo;
        const std::string prefix = "blk." + std::to_string(l) + ".";
        const bool fp32 = use_float_expert_layer(g, l, reference_quant);
        for (int p = 0; p < 3; ++p) {
            const std::string tname = prefix + kGlmExpertProjection[p];
            const auto &t = g.tensors.at(tname);
            if (fp32) {
                auto raw = g.read(t);
                std::vector<float> values(elements(t));
                dequantize_host_rows(t.type, raw.data(), values.data(), values.size() / t.ne[0], t.ne[0]);
                local[ll].float_experts[p] = {upload(values.data(), values.size() * sizeof(float)),
                                              GGML_F32, int(values.size() / t.ne[0]), int(t.ne[0])};
                continue;
            }
            const WeightFormat *wf = nullptr;
            size_t st = 0, ax = 0;
            if (!expert_proj_layout(t, wf, st, ax))
                throw std::runtime_error("deepseek41: unsupported routed weight layout for " + tname +
                                         " (GGML type " + std::to_string(t.type) +
                                         "; routed experts require a supported quantized expert format or an all-F32 layer)");
            const int cols = int(t.ne[0]), rows = int(t.ne[1]);
            if (p == 0 && wf->has_expert_a8()) {
                exp_fmts[size_t(ll)] = wf;
                if (!a8_exp_fmt) a8_exp_fmt = wf;
                if (const auto it = g.kv.find("tqllm.a8." + prefix + "gate_input");
                    it != g.kv.end() && !it->second.str.empty()) {
                    const std::vector<char> desc_raw(it->second.str.begin(), it->second.str.end());
                    moe_a8_in_desc[size_t(ll)] = wf->load_a8_input(desc_raw, cfg.hidden, put_a8, s());
                    if (cfg.n_expert_shared && size_t(ll) < shared_gate_a8_key.size() &&
                        !shared_gate_a8_key[size_t(ll)].empty() &&
                        shared_gate_a8_key[size_t(ll)] == shared_up_a8_key[size_t(ll)] &&
                        wf->a8_input_key(desc_raw.data(), desc_raw.size()) == shared_gate_a8_key[size_t(ll)])
                        local[size_t(ll)].shared_gu_uses_moe_a8 = true;
                }
            }
            const auto wkey = std::make_tuple(wf, rows, cols, st);
            if (std::find(warmed.begin(), warmed.end(), wkey) == warmed.end()) {
                wf->warm_expert_bank(rows, cols, st);
                warmed.push_back(wkey);
            }
            if (t.slot_bytes) {
                if (!t.slice_layouts || !t.read_slice_body)
                    throw std::runtime_error("deepseek41: " + tname + " has padded expert slots without a slot reader");
                for (size_t e = 0; e < t.slice_layouts->size(); ++e)
                    if (!wf->expert_layout_supported((*t.slice_layouts)[e]))
                        throw std::runtime_error("deepseek41: expert " + std::to_string(e) + " of " + tname +
                                                 " has unsupported layout " + std::to_string(unsigned((*t.slice_layouts)[e])));
            }
            const int mmq_id = wf->gemm_f32_id() >= 0 ? wf->gemm_f32_id() : wf->expert_kernel_id();
            if (mmq_id >= 0 && tqllm_cuda::mmq_supports(mmq_id, cols)) any_mmq = true;
            const int bpb = tqllm_cuda::tiled_block_bytes(wf->expert_kernel_id());
            if (bpb <= 0 || (rows % 16) != 0 || (cols % 128) != 0) all_banked_tileable = false;
            experts_file = t.file.empty() ? g.path : t.file;
            const MappedGguf *mapping = nullptr;
            std::shared_ptr<os::ReadFile> raw_file;
            std::function<std::vector<char>(uint64_t)> make_slice;
            std::function<void(uint64_t, char *, size_t, bool)> read_slice_body;
            std::function<void(uint64_t, int, int, char *, size_t, bool)> read_slice_part;
            std::function<void(uint64_t, int, int, char *, size_t, char *, size_t, bool)> read_pair_slice_part;
            if (t.make_slice) {
                make_slice = t.make_slice;
                read_slice_body = t.read_slice_body;
                read_slice_part = t.read_slice_part;
                read_pair_slice_part = t.read_pair_slice_part;
            } else {
                const auto &path = t.file.empty() ? g.path : t.file;
                auto &m = shard[path];
                if (!m) {
                    maps.push_back(std::make_unique<MappedGguf>(path));
                    m = maps.back().get();
                }
                mapping = m;
                m->advise_random(tname);
                auto &rf = shard_files[path];
                if (!rf) {
                    rf = std::make_shared<os::ReadFile>(path);
                    rf->advise_random();
                }
                raw_file = rf;
            }
            if (!wf->has_load_into() || (!mapping && !make_slice)) tier_ok = false;
            const uint64_t n_exp = gguf_expert_count(t);
            const size_t raw_b = t.slot_bytes ? size_t(t.slot_bytes)
                                              : (n_exp && (t.bytes % n_exp) == 0 ? size_t(t.bytes / n_exp) : 0u);
            const size_t dst_off = slot_bytes[size_t(ll)];
            (*projs)[size_t(ll)][size_t(p)] = {
                mapping, std::move(raw_file), std::move(make_slice), std::move(read_slice_body),
                std::move(read_slice_part), std::move(read_pair_slice_part),
                tname, t.type, wf, rows, cols, st, ax, raw_b, dst_off, bpb, t.slice_layouts};
            slot_bytes[size_t(ll)] += st + ax;
        }
    }
    shared_gate_a8_key.clear(); shared_gate_a8_key.shrink_to_fit();
    shared_up_a8_key.clear(); shared_up_a8_key.shrink_to_fit();
    finalize_a8_workspaces(exp_fmts);
    const size_t slot_total = std::accumulate(slot_bytes.begin(), slot_bytes.end(), size_t(0));
    const int local_ranks = std::max(1, tp ? tp->local_ranks() : 1);
    const int world_ranks = std::max(local_ranks, tp ? tp->world() : 1);
    const bool sync_local_tier = (tp && local_ranks > 1 && local_ranks == world_ranks);
    if (!slot_total && !sync_local_tier) return;
    if (!slot_total) {
        struct TierShareMsg { uint64_t deficit, extra_host; };
        const TierShareMsg msg{0u, engram.cache_bytes() + ((dspark && dspark->cpu_experts_enabled()) ? dspark->cpu_experts_bytes() : 0u)};
        std::vector<TierShareMsg> all(static_cast<size_t>(local_ranks));
        tp->ctl_all_gather(&msg, all.data(), sizeof msg);
        return;
    }
    layer_sized.assign(local.size(), nullptr);
    layer_banks.assign(local.size(), {});
    bool any_layer_sized = false;
    for (size_t ll = 0; ll < local.size(); ++ll) {
        if (!slot_bytes[ll]) continue;
        const auto &pr = (*projs)[ll];
        layer_banks[ll].slot = slot_bytes[ll];
        if (!pr[0].aux_stride && !pr[1].aux_stride && !pr[2].aux_stride) {
            layer_sized[ll] = build_gguf_sized_slots(
                {&g.tensors.at(pr[0].name), &g.tensors.at(pr[1].name), &g.tensors.at(pr[2].name)},
                {pr[0].stride, pr[1].stride, pr[2].stride},
                cfg.n_experts, cfg.n_experts_used);
            if (layer_sized[ll]) {
                layer_banks[ll].sized = layer_sized[ll];
                any_layer_sized = true;
            }
        }
    }
    // Warm MMQ runtime state before measuring free VRAM so its module allocations do not eat into keep_free.
    if (any_mmq) tqllm_cuda::mmq_warm();
    // Both first builds and rebuilds charge packed bytes only; leave their physical tails outside the slot plan.
    const size_t padding = std::count_if(slot_bytes.begin(), slot_bytes.end(), [](size_t b) { return b != 0; }) * kExpertBankMaxPadding;

    // Optional elastic pinned host expert tier on discrete PCIe GPUs (Flash-Next 512 MiB chunk model):
    // chunks attach lazily via fit_host_tier() after --fit settles (never during OOM retries), while we
    // reserve the estimated CUDA host-mapping page-table VRAM upfront in `padding` so --fit stays exact.
    if (slot_total < (size_t(1) << 20)) tier_ok = false;
    size_t max_slot_b = 0, total_all_experts_b = 0, min_bank = 0;
    for (size_t ll = 0; ll < slot_bytes.size(); ++ll) {
        const size_t sb = slot_bytes[ll];
        if (!sb) continue;
        max_slot_b = std::max(max_slot_b, sb);
        total_all_experts_b += layer_banks[ll].at(cfg.n_experts);
        min_bank += layer_banks[ll].at(cfg.n_experts_used);
    }
    size_t model_all_experts_b = 0;
    for (int l = 0; l < cfg.n_layer; ++l) {
        if (use_float_expert_layer(g, l, reference_quant)) continue;
        const std::string prefix = "blk." + std::to_string(l) + ".";
        std::array<const GgufTensor *, 3> ts{nullptr, nullptr, nullptr};
        std::array<uint64_t, 3> ub{0u, 0u, 0u};
        size_t lb = 0;
        for (int p = 0; p < 3; ++p) {
            const auto it = g.tensors.find(prefix + kGlmExpertProjection[p]);
            if (it == g.tensors.end()) { lb = 0; break; }
            const size_t b = bank_slot_bytes(it->second);
            if (!b) { lb = 0; break; }
            ts[size_t(p)] = &it->second;
            ub[size_t(p)] = uint64_t(b);
            lb += b;
        }
        if (!lb) continue;
        const auto sz = build_gguf_sized_slots(ts, ub, cfg.n_experts, cfg.n_experts_used);
        model_all_experts_b += sz ? sz->bytes(cfg.n_experts) : (lb * size_t(cfg.n_experts));
    }
    int coherent = 0, integrated = 0;
    {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            if (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess)
                coherent = 0;
            if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess)
                integrated = 0;
        }
    }
    const bool bypass_startup_cache = ds41_should_bypass_loader_page_cache(
        coherent != 0 || integrated != 0, /*any_partial_experts=*/true,
        model_all_experts_b, size_t(ds41_gguf_tensor_bytes(g)), host_ram_bytes());
    if (bypass_startup_cache) {
        // Reclaim dense-weight GGUF file pages cached by load_weights() BEFORE measuring free unified memory
        // and sizing expert banks so startup page cache never steals bank slots or pushes the host into swap.
        std::map<std::string, bool> dropped_paths;
        auto drop_path = [&](const std::string &p) {
            if (p.empty() || !dropped_paths.emplace(p, true).second) return;
            os::ReadFile df(p);
            if (df.ok()) (void) df.drop_cache(0, 0);
        };
        drop_path(g.path);
        for (const auto &kv : g.tensors) drop_path(kv.second.file);
        for (const auto &m : maps) m->release_pages();
    }
    if (!budget) {
        keep_free = ds41_effective_keep_free(keep_free, integrated != 0, total_all_experts_b, engram.cache_bytes());
        decode_keep_free = std::max(decode_keep_free, keep_free);
    }
    // Check per-size-class blocks inside one elastic chunk so no active layer class is ever empty.
    const double tier_class_ratio = any_layer_sized ? 1.05 : 1.0;
    HostExpertTier::ChunkPack tier_pack{};
    if (tier_ok) {
        tier_pack = HostExpertTier::pack_chunk(
            slot_bytes, kDs41HostTierChunk, 0, {}, tier_class_ratio, 0, layer_sized);
        for (size_t ll = 0; ll < local.size(); ++ll) {
            if (slot_bytes[ll] && tier_pack.per_layer[ll] <= 0) { tier_ok = false; break; }
        }
    }
    const size_t free_pre = device_free_bytes();
    const bool likely_partial = free_pre < total_all_experts_b + keep_free + padding;
    host_tier_plan = Ds41HostTierPlan{};
    host_tier_min_blocks = size_t(std::max(cfg.n_experts_used * int(local.size()), 256));
    host_tier_total_experts_b = total_all_experts_b;
    host_tier_model_experts_b = model_all_experts_b;
    host_tier_model_total_b = size_t(ds41_gguf_tensor_bytes(g));
    const bool tier_cand = !coherent && tier_ok && likely_partial && max_slot_b > 0;
    const size_t my_extra_host =
        engram.cache_bytes() + ((dspark && dspark->cpu_experts_enabled()) ? dspark->cpu_experts_bytes() : 0u);
    const auto est_vram = tier_cand ? ds41_choose_expert_budget(free_pre, keep_free, padding, min_bank, budget)
                                    : Ds41BudgetDecision{};
    const size_t est_vram_b = (tier_cand && est_vram.fits) ? est_vram.budget : 0u;
    const size_t my_def_b = (tier_cand && total_all_experts_b > est_vram_b) ? (total_all_experts_b - est_vram_b) : 0u;
    size_t sum_def_b = 0u, sum_extra_host = my_extra_host;
    if (sync_local_tier) {
        struct TierShareMsg { uint64_t deficit, extra_host; };
        const TierShareMsg msg{uint64_t(my_def_b), uint64_t(my_extra_host)};
        std::vector<TierShareMsg> all(static_cast<size_t>(local_ranks));
        tp->ctl_all_gather(&msg, all.data(), sizeof msg);
        sum_extra_host = 0u;
        for (const auto & r : all) {
            sum_def_b += size_t(r.deficit);
            sum_extra_host += size_t(r.extra_host);
        }
    }
    if (tier_cand) {
        const size_t min_bytes = host_tier_min_blocks * max_slot_b;
        const auto env = read_host_tier_env("deepseek41");
        host_tier_reserve_explicit = (env.reserve_bytes > 0);
        const bool model_exceeds_ram =
            host_ram_bytes() > 0 && std::max(model_all_experts_b, host_tier_model_total_b) > host_ram_bytes();
        double rank_tier_weight = 0.0, total_tier_weight = 0.0;
        size_t extra_host_reserved = my_extra_host;
        if (sync_local_tier && sum_def_b > 0 && my_def_b > 0) {
            rank_tier_weight = double(my_def_b);
            total_tier_weight = double(sum_def_b);
            const double share = std::clamp(rank_tier_weight / total_tier_weight, 0.0, 1.0);
            extra_host_reserved = size_t(double(sum_extra_host) * share);
        } else {
            ds41_host_tier_deficit_weights(total_all_experts_b, model_all_experts_b, est_vram_b, local_ranks,
                                           rank_tier_weight, total_tier_weight);
        }
        host_tier_plan = ds41_plan_host_tier(
            initial_host_avail, host_ram_bytes(), total_all_experts_b, model_all_experts_b,
            local_ranks, world_ranks, min_bytes, env, is_wsl(), rank_tier_weight, total_tier_weight,
            extra_host_reserved, ds41_os_direct_io_supported(), model_exceeds_ram,
            local_ranks > 1 ? kHostPinnedPtBytes4kPerGib : host_pinned_pt_bytes_per_gib(uint64_t(initial_host_avail)));
    }

    constexpr int kTransientScratchSlots = 8;
    size_t cpu_lane_vram_b = 0;
    if (host_tier_plan.elastic_chunks > 0 && HostTierCpuExec::default_threads() > 0) {
        const size_t max_cpu_tok = size_t(std::min(chunk, HostTierCpuExec::kMaxTokens));
        const size_t max_cpu_asg = max_cpu_tok * size_t(cfg.n_experts_used);
        const size_t scr_vram_b = max_slot_b > 0
            ? (size_t(kTransientScratchSlots) * max_slot_b + 6u * (size_t(65536) + 256u))
            : 0;
        // Reserve CPU-lane device output/index buffers + shared 8-slot transient GPU scratch + allocator slack
        // upfront so post-plan allocations never push free VRAM below keep_free and trigger a --fit context shrink.
        cpu_lane_vram_b = max_cpu_asg * (size_t(cfg.hidden) * sizeof(__nv_bfloat16) + sizeof(int)) +
                          kDs41ScrIdsCap * sizeof(int) + scr_vram_b + (size_t(16) << 20);
    }
    const size_t padding_with_tier = padding + host_tier_plan.vram_overhead + cpu_lane_vram_b;
    const size_t free = device_free_bytes();
    const auto decision = ds41_choose_expert_budget(free, keep_free, padding_with_tier, min_bank, budget);
    if (!decision.fits)
        throw std::runtime_error("deepseek41: out of memory for expert banks (reduce --context or change --split-at)");
    budget = decision.budget;

    // Optional per-layer slot weights fitted from a route trace ("<model>.slots" beside the GGUF).
    std::vector<double> spread(local.size(), 0.0);
    std::vector<double> weights;
    try {
        weights = ds41_slot_weights(layer_slots_text(nullptr, g.path), cfg.n_layer);
    } catch (const std::invalid_argument &e) {
        throw std::invalid_argument(std::string(e.what()) + " in " + g.path + ".slots");
    }
    if (!weights.empty()) {
        for (int l = lo; l < hi; ++l)
            if (slot_bytes[size_t(l - lo)] > 0) spread[size_t(l - lo)] = weights[size_t(l)];
    }
    const auto plan = expert_layer_slots(budget, layer_banks, spread, cfg.n_experts_used, cfg.n_experts);
    // Only charge lazy/unallocated VRAM in expert_bytes (cpu_lane_vram_b is allocated below before returning).
    expert_bytes = plan.bytes + padding + host_tier_plan.vram_overhead;
    host_tier_vram_bank_b = plan.bytes;
    layer_slot_bytes = std::move(slot_bytes);
    layer_planned_slots = plan.slots;
    res_slot_cache.resize(local.size());
    const int max_slots = *std::max_element(plan.slots.begin(), plan.slots.end());
    max_layer_slot_bytes = max_slot_b;
    bool any_partial = false;
    int min_planned_slots = 0;
    for (size_t ll = 0; ll < local.size(); ++ll) {
        if (!layer_slot_bytes[ll]) continue;
        if (plan.slots[ll] < cfg.n_experts) any_partial = true;
        min_planned_slots = min_planned_slots ? std::min(min_planned_slots, plan.slots[ll]) : plan.slots[ll];
    }
    any_partial_experts = any_partial;
    high_residency_experts = !any_partial || ds41_is_high_residency_bank(min_planned_slots, cfg.n_experts);
    if (high_residency_experts) copy_idx = SuffixCopy{SuffixCopyOptions{2, 2, 64, 64}};
    const bool bypass_loader_cache = ds41_should_bypass_loader_page_cache(
        coherent != 0 || integrated != 0, any_partial,
        model_all_experts_b, host_tier_model_total_b, host_ram_bytes());
    const MixedExpertCache::Source source = [projs, bypass_loader_cache](int l, int expert) {
        std::array<ExpertPayload, 3> out{};
        const auto &lp = (*projs)[size_t(l)];
        for (int p = 0; p < 3; ++p) {
            if (p == 0 && lp[0].read_pair_slice_part && lp[0].direct_slice_ok(false) && lp[1].direct_slice_ok(false)) {
                auto b0 = std::make_shared<std::vector<char>>(lp[0].stride);
                auto b1 = std::make_shared<std::vector<char>>(lp[1].stride);
                lp[0].read_pair_slice_part(uint64_t(expert), 0, 1, b0->data(), b0->size(), b1->data(), b1->size(), false);
                out[0] = {lp[0].type, {b0->data(), b0->size()}, std::move(b0)};
                out[1] = {lp[1].type, {b1->data(), b1->size()}, std::move(b1)};
                ++p;
                continue;
            }
            const auto &src = lp[size_t(p)];
            if (src.slice_layouts) {
                auto buf = std::make_shared<std::vector<char>>(src.stride);
                src.read_slice_body(uint64_t(expert), buf->data(), buf->size(), false);
                out[size_t(p)] = {src.type, {buf->data(), buf->size()}, std::move(buf)};
            } else if (src.make_slice) {
                auto buf = std::make_shared<std::vector<char>>(src.make_slice(uint64_t(expert)));
                out[size_t(p)] = {src.type, {buf->data(), buf->size()}, std::move(buf)};
            } else {
                const os::ReadFile *df = nullptr;
                uint64_t foff = 0;
                if (bypass_loader_cache && src.map && src.raw_file && src.raw_file->ok()) {
                    std::string fpath;
                    size_t fbytes = 0;
                    if (src.map->expert_range(src.name, uint64_t(expert), fpath, foff, fbytes) && fbytes > 0) {
                        df = src.raw_file.get();
                    }
                }
                out[size_t(p)] = {src.type, src.map->expert(src.name, uint64_t(expert)), {}, false, df, foff};
            }
        }
        return out;
    };
    bank = std::make_unique<MixedExpertCache>(int(local.size()), cfg.n_experts, cfg.hidden, cfg.ff_exp, max_slots, budget, source, s());
    // tier_lag = 1 recycles completed HostTier blocks on the next layer deterministically without starving
    // safe_free_blocks() across short prefill/verify passes (default lag = layers keeps blocks pinned for a full pass).
    bank->set_deterministic(true, /*tier_lag=*/1u);
    auto caps = plan.slots;
    for (int &cap : caps) cap = std::max(cap, 1);
    bank->set_layer_slots(caps);
    for (size_t ll = 0; ll < local.size(); ++ll) {
        for (int p = 0; p < 3; ++p)
            if (const auto &lay = (*projs)[ll][size_t(p)].slice_layouts) bank->set_expert_layouts(int(ll), p, lay);
        if (layer_sized[ll]) bank->set_sized_slots(int(ll), layer_sized[ll]);
    }
    bank_miss_stream = bank->set_miss_stream(miss_stream.get());
    const size_t min_class_blocks = size_t(std::max(32, 4 * cfg.n_experts_used));
    bool use_deficit_class_weights = false;
    int tier_cap_chunks = 0;
    if (tier_ok && host_tier_plan.elastic_chunks > 0) {
        const int cap_ch = any_layer_sized ? host_tier_plan.elastic_chunks : 0;
        auto pack_weighted = [&](size_t cb) {
            return HostExpertTier::pack_chunk(layer_slot_bytes, cb, cfg.n_experts, plan.slots,
                                              tier_class_ratio, cap_ch, layer_sized);
        };
        const auto wp = pack_weighted(host_tier_plan.chunk_bytes);
        bool ok = true;
        for (size_t ll = 0; ll < local.size(); ++ll) {
            if (layer_slot_bytes[ll] && wp.per_layer[ll] <= 0) { ok = false; break; }
        }
        if (ok) {
            tier_pack = wp;
            use_deficit_class_weights = true;
            tier_cap_chunks = cap_ch;
            host_tier_try_trim_chunks(
                host_tier_plan.chunk_bytes, host_tier_plan.elastic_chunks, host_tier_plan.want_bytes,
                wp, &tier_pack, nullptr, max_slot_b, host_tier_min_blocks, min_class_blocks, pack_weighted);
        } else if (host_tier_plan.chunk_bytes != kDs41HostTierChunk) {
            tier_pack = HostExpertTier::pack_chunk(layer_slot_bytes, host_tier_plan.chunk_bytes, 0, {}, tier_class_ratio, 0, layer_sized);
        }
    }
    host_tier_min_viable_chunks = tier_ok
        ? host_tier_min_chunks_for_classes(host_tier_min_blocks, size_t(tier_pack.total_blocks),
                                           tier_pack.per_class, tier_pack.class_expert_counts, min_class_blocks)
        : std::numeric_limits<int>::max();
    const bool will_create_host_tier =
        any_partial && host_tier_plan.elastic_chunks >= host_tier_min_viable_chunks && host_tier_plan.elastic_chunks > 0;
    if (will_create_host_tier && any_layer_sized)
        for (size_t ll = 0; ll < local.size(); ++ll) if (layer_sized[ll]) bank->set_compact_host_blocks(int(ll), true);
    const int cpu_threads = HostTierCpuExec::default_threads();
    auto make_cpu_desc = [&](size_t ll) {
        const auto &pr = (*projs)[ll];
        HostTierCpuLayerDesc d{};
        d.gate_type = pr[0].type;
        d.up_type = pr[1].type;
        d.down_type = pr[2].type;
        d.piece[0] = pr[0].stride; d.piece[1] = pr[0].aux_stride;
        d.piece[2] = pr[1].stride; d.piece[3] = pr[1].aux_stride;
        d.piece[4] = pr[2].stride; d.piece[5] = pr[2].aux_stride;
        d.swiglu_limit = cfg.swiglu_clamp_exp[size_t(lo) + ll];
        if (will_create_host_tier && layer_sized[ll]) d.compact_sized = layer_sized[ll];
        return d;
    };
    // Keep bank rows untiled when CPU-lane supports local layers and VRAM/RAM pressure warrants co-execution
    // across HostTierCpuExec (DDR) and GPU transient scratch (PCIe): partial-RAM rank, full model > host RAM,
    // or low VRAM coverage (< 25% of rank experts). Full-RAM high-VRAM models (e.g. UD-IQ1_S on 128 GB RAM)
    // keep tiled GPU banks untouched.
    // Note: tiled_experts_guard tracks a process-wide tiling flag (production --split layer runs one OS process per rank).
    bool prefer_untiled_cpu_lane = false;
    if (all_banked_tileable && will_create_host_tier && cpu_threads > 0) {
        const size_t planned_host_b = size_t(host_tier_plan.elastic_chunks) * host_tier_plan.chunk_bytes;
        const bool model_experts_exceed_ram = host_ram_bytes() > 0 && model_all_experts_b > host_ram_bytes();
        if (ds41_target_cpu_lane_effective(/*untiled_supported=*/false, /*tileable_supported=*/true,
                                           uint64_t(total_all_experts_b), uint64_t(plan.bytes),
                                           uint64_t(planned_host_b), model_experts_exceed_ram)) {
            for (size_t ll = 0; ll < local.size(); ++ll) {
                if (!layer_slot_bytes[ll] || layer_planned_slots[ll] >= cfg.n_experts) continue;
                if (HostTierCpuExec::supports_layer(make_cpu_desc(ll), cfg.hidden, cfg.ff_exp)) {
                    prefer_untiled_cpu_lane = true;
                    break;
                }
            }
        }
    }
    // Guard against layout mismatch: GPU-resident DSpark stacks load untiled, so if a resident drafter uses a
    // format whose grouped matvec consults the global tiled flag (e.g. Q4_K), keep target banks untiled too.
    const bool dspark_untiled_conflict = dspark && dspark->has_tileable_gpu_experts();
    tiled_experts = all_banked_tileable && !prefer_untiled_cpu_lane && !dspark_untiled_conflict;
    tiled_experts_guard.set(tiled_experts);
    bank->set_tiled_experts(tiled_experts);
    // Probe per-layer expert bank layouts upfront (zero VRAM, zero disk reads) so borrowed or cold layers
    // can stream through transient GPU scratch without allocating temporary VRAM banks.
    for (size_t ll = 0; ll < local.size(); ++ll) {
        if (!layer_slot_bytes[ll]) continue;
        const auto &pr = (*projs)[ll];
        (void)bank->probe_layer_layout(int(ll), {pr[0].type, pr[1].type, pr[2].type},
                                       {pr[0].raw_bytes, pr[1].raw_bytes, pr[2].raw_bytes});
    }
    // Overlap CPU GGUF expert repacking with the PCIe copies of earlier misses on the miss stream.
    bank->set_loader_miss_pipeline(true);
    // lent banks come back with their hottest experts; the rest drip in while the ranks wait on each other or idle
    bank->set_loader_drip(true);
    bank->set_adaptive_heat(true);
    if (will_create_host_tier) {
        const bool direct_io_ok = ds41_os_direct_io_supported();
        bool has_slice_part = false;
        if (direct_io_ok) {
            for (size_t ll = 0; ll < local.size() && !has_slice_part; ++ll) {
                if (!layer_slot_bytes[ll]) continue;
                for (int p = 0; p < 3; ++p) {
                    const auto &pr = (*projs)[ll][size_t(p)];
                    if ((pr.read_slice_part || pr.read_pair_slice_part) && pr.direct_slice_ok(tiled_experts)) {
                        has_slice_part = true;
                        break;
                    }
                }
            }
        }
        const Ds41HostTierPartPlan part_plan = ds41_host_tier_part_plan(
            int(std::thread::hardware_concurrency()), local_ranks, direct_io_ok, has_slice_part);
        auto sized_copy = std::make_shared<std::vector<std::shared_ptr<const SizedSlots>>>(layer_sized);
        auto load_part_fn = [projs, sized_copy, tiled = tiled_experts, per_proj_parts = part_plan.per_proj_parts,
                             discard = host_tier_discard_pages](int l, int expert, int part_idx, char *dst) {
            thread_local std::vector<char> scratch, slice_buf;
            const bool drop_pages = discard && discard->load(std::memory_order_relaxed);
            const auto &lp = (*projs)[size_t(l)];
            const int gu_parts = 2 * per_proj_parts;
            if (part_idx < gu_parts && lp[0].read_pair_slice_part &&
                lp[0].direct_slice_ok(tiled) && lp[1].direct_slice_ok(tiled)) {
                size_t off0 = 0, b0 = 0, off1 = 0, b1 = 0;
                const SizedSlots * sz = (*sized_copy)[size_t(l)].get();
                sized_slot_compact_plane(sz, expert, 0, lp[0].dst_off, lp[0].stride, off0, b0);
                sized_slot_compact_plane(sz, expert, 1, lp[1].dst_off, lp[1].stride, off1, b1);
                lp[0].read_pair_slice_part(uint64_t(expert), part_idx, gu_parts,
                                           dst + off0, b0, dst + off1, b1, drop_pages);
                return;
            }
            const int p = part_idx / per_proj_parts;
            const int slice_idx = part_idx % per_proj_parts;
            const auto &pr = lp[size_t(p)];
            size_t dst_off = 0, dst_b = 0;
            sized_slot_compact_plane((*sized_copy)[size_t(l)].get(), expert, p,
                                     pr.dst_off, pr.stride, dst_off, dst_b);
            char *dst_p = dst + dst_off;
            char *dst_aux = pr.aux_stride ? (dst_p + dst_b) : nullptr;
            const bool direct_ok = pr.direct_slice_ok(tiled);
            if (direct_ok && pr.read_slice_part) {
                pr.read_slice_part(uint64_t(expert), slice_idx, per_proj_parts, dst_p, dst_b, drop_pages);
                return;
            }
            // Projections without direct multi-part slicing load once on slice_idx == 0; extra stripe slots are no-ops.
            if (slice_idx > 0) return;
            if (direct_ok && pr.read_slice_body) {
                pr.read_slice_body(uint64_t(expert), dst_p, dst_b, drop_pages);
                return;
            }
            GgufBytes raw{};
            bool used_direct = false;
            if (pr.make_slice) {
                slice_buf = pr.make_slice(uint64_t(expert));
                raw = {slice_buf.data(), slice_buf.size()};
            } else if (drop_pages && pr.map && pr.raw_file && pr.raw_file->ok()) {
                std::string fpath;
                uint64_t foff = 0;
                size_t fbytes = 0;
                if (pr.map->expert_range(pr.name, uint64_t(expert), fpath, foff, fbytes) && fbytes > 0) {
                    if (slice_buf.size() < fbytes) slice_buf.resize(fbytes);
                    const int64_t got = pr.raw_file->read_direct_at(slice_buf.data(), fbytes, foff);
                    if (got == int64_t(fbytes)) {
                        raw = {slice_buf.data(), fbytes};
                        used_direct = true;
                    }
                }
            }
            if (!raw.data) raw = pr.map->expert(pr.name, uint64_t(expert));
            Mat m{};
            if (tiled && pr.tile_bpb > 0) {
                if (scratch.size() < dst_b) scratch.resize(dst_b);
                if (!pr.wf->load_into(raw.data, raw.size, pr.rows, pr.cols, scratch.data(), dst_b, dst_aux, pr.aux_stride, m))
                    throw std::logic_error("deepseek41: host tier load_into refused " + pr.name);
                tqllm_cuda::tile_expert_rows(scratch.data(), dst_p, pr.rows, pr.cols, pr.tile_bpb);
            } else {
                if (!pr.wf->load_into(raw.data, raw.size, pr.rows, pr.cols, dst_p, dst_b, dst_aux, pr.aux_stride, m))
                    throw std::logic_error("deepseek41: host tier load_into refused " + pr.name);
            }
            if (drop_pages && !used_direct && pr.map) (void) pr.map->discard_pages(raw);
        };
        auto load_fn = [load_part_fn, n_parts = part_plan.n_parts](int l, int expert, char *dst) {
            for (int pt = 0; pt < n_parts; ++pt) load_part_fn(l, expert, pt, dst);
        };
        layer_tier_per_chunk = std::move(tier_pack.per_layer);
        host_tier = std::make_unique<HostExpertTier>(
            int(local.size()), cfg.n_experts, layer_slot_bytes,
            nullptr, 0, std::move(load_fn), part_plan.readers,
            host_tier_plan.chunk_bytes, host_tier_plan.elastic_chunks,
            use_deficit_class_weights ? cfg.n_experts : 0,
            use_deficit_class_weights ? plan.slots : std::vector<int>{},
            tier_class_ratio, tier_cap_chunks, layer_sized);
        host_tier->set_part_loader(part_plan.n_parts, std::move(load_part_fn));
        host_tier_target_chunks = host_tier->chunks();
        if (host_ram_bytes() > 0 && std::max(model_all_experts_b, host_tier_model_total_b) > host_ram_bytes()) {
            // Reclaim clean GGUF page cache populated during load_weights() across all shards before any rank
            // faults and pins tens of GiB of HostTier chunks, preventing Linux kswapd from pushing anonymous RAM to swap.
            for (const auto & m : maps) {
                if (m) (void) m->discard_pages();
            }
            for (const auto & kv : shard_files) {
                if (kv.second && kv.second->ok()) (void) kv.second->drop_cache(0, 0);
            }
            if (!g.path.empty()) {
                for (const auto & sp : gguf_split_paths(g.path)) {
                    os::ReadFile rf(sp);
                    if (rf.ok()) (void) rf.drop_cache(0, 0);
                }
            }
        }
    } else {
        host_tier_plan = Ds41HostTierPlan{};
        host_tier_target_chunks = 0;
    }
    layer_cpu_desc.assign(local.size(), HostTierCpuLayerDesc{});
    layer_cpu_cost.assign(local.size(), HostTierCpuTiming{});
    layer_cpu_eligible.assign(local.size(), 0);
    int n_cpu_layers = 0;
    if (host_tier && cpu_threads > 0) {
        for (size_t ll = 0; ll < local.size(); ++ll) {
            if (!layer_slot_bytes[ll] || layer_planned_slots[ll] >= cfg.n_experts) continue;
            const auto &pr = (*projs)[ll];
            const bool any_tiled = tiled_experts && (pr[0].tile_bpb > 0 || pr[1].tile_bpb > 0 || pr[2].tile_bpb > 0);
            if (any_tiled) continue;
            const HostTierCpuLayerDesc d = make_cpu_desc(ll);
            if (HostTierCpuExec::supports_layer(d, cfg.hidden, cfg.ff_exp)) {
                layer_cpu_desc[ll] = d;
                layer_cpu_eligible[ll] = 1;
                ++n_cpu_layers;
            }
        }
        if (n_cpu_layers > 0) {
            const size_t max_cpu_tok = size_t(std::min(chunk, HostTierCpuExec::kMaxTokens));
            const size_t max_cpu_asg = max_cpu_tok * size_t(cfg.n_experts_used);
            pinned_cpu_x = alloc_host<__half>(max_cpu_tok * size_t(cfg.hidden));
            pinned_cpu_out = alloc_host<uint16_t>(max_cpu_asg * size_t(cfg.hidden));
            pinned_cpu_asg = alloc_host<int>(max_cpu_asg);
            pinned_scr_ids = alloc_host<int>(kDs41ScrIdsCap);
            dev_scr_ids = alloc<int>(kDs41ScrIdsCap);
            cpu_out_dev_b = alloc<__nv_bfloat16>(max_cpu_asg * size_t(cfg.hidden));
            cpu_asg_dev_ids = alloc<int>(max_cpu_asg);
            cpu_x_f32.resize(max_cpu_tok * size_t(cfg.hidden));
            cpu_exec = std::make_unique<HostTierCpuExec>(cfg.hidden, cfg.ff_exp, cpu_threads);
            cpu_lane_scratch_bytes = max_slot_b > 0 ? bank->init_transient_scratch(kTransientScratchSlots, max_slot_b) : 0;
            cpu_lane_calibrated = false;
            // Calibration (PCIe H2D, host DDR streaming BW, and cold-RAM CPU kernel timing)
            // runs inside fit_host_tier(), which builtin_cuda serializes one rank at a time so concurrent
            // multi-GPU local ranks never contend on CPU/DDR during measurement.
        }
    }
    drip_bw_bpus = host_tier ? (pcie_h2d_gbps > 0.0 ? pcie_h2d_gbps * 1000.0 : 8000.0) : 2000.0;
    std::fprintf(stderr, "deepseek41: layers %d..%d, expert banks up to %d/%d slots (%.2f GiB planned)\n",
                 lo, hi - 1, max_slots, cfg.n_experts, double(plan.bytes) / (size_t(1) << 30));
}

void Ds41Cuda::finalize_a8_workspaces(const std::vector<const WeightFormat *> &exp_fmts) {
    const int H = cfg.hidden, F = cfg.ff_exp, K = cfg.n_experts_used;
    const int max_n = std::max(chunk, kDs41VerifyMax);
    const A8ExpertRoutes r_flat{nullptr, nullptr, nullptr, max_n, K};
    for (size_t ll = 0; ll < local.size() && ll < exp_fmts.size(); ++ll) {
        const WeightFormat *wf = exp_fmts[ll];
        if (!wf || !wf->has_expert_a8()) continue;
        if (ll < moe_a8_in_desc.size() && moe_a8_in_desc[ll].meta) {
            a8_shared_act_bytes = std::max(a8_shared_act_bytes, wf->a8_act_bytes(H, max_n));
        }
        const auto need = a8_expert_ws_need(wf, wf, H, F, r_flat, /*paired=*/true);
        a8_exp_act_ws_bytes = std::max(a8_exp_act_ws_bytes, need.act);
        a8_exp_extra_ws_bytes = std::max(a8_exp_extra_ws_bytes, need.extra);
    }
    // Dense A8 and routed expert A8 run sequentially on stream s(): unify into one buffer
    // [a8_exp_extra_ws | a8_exp_act_ws] aliased with a8_dense_ws.
    const size_t exp_act_off = (a8_exp_extra_ws_bytes + 15u) & ~size_t(15u);
    a8_dense_ws_bytes = std::max(a8_dense_ws_bytes, exp_act_off + a8_exp_act_ws_bytes);
    if (a8_dense_ws_bytes > 0) a8_dense_ws = allocate(a8_dense_ws_bytes);
    if (a8_exp_extra_ws_bytes > 0) a8_exp_extra_ws = a8_dense_ws;
    if (a8_exp_act_ws_bytes > 0) a8_exp_act_ws = static_cast<char *>(a8_dense_ws) + exp_act_off;
    if (a8_shared_act_bytes > 0) a8_shared_act_buf = allocate(a8_shared_act_bytes);
}

void Ds41Cuda::calibrate_cpu_lane_once() {
    if (cpu_lane_calibrated) return;
    cpu_lane_calibrated = true;
    host_tier_trim_heap();
    if (!cpu_exec) return;

    SpeedStore store(auto_drafter_cache() / "speeds", gpu_identity(), cpu_exec->threads());
    cudaStream_t ps = miss_stream ? miss_stream.get() : s();
    const HostTierSpeeds sp = host_tier_speeds(store, cpu_exec.get(), layer_cpu_desc, layer_cpu_eligible, layer_slot_bytes,
                                               experts_file, [&] { return measure_pcie_h2d_gbps(ps); });
    host_tier_trim_heap();
    pcie_h2d_gbps = sp.pcie_gbps;
    host_ddr_gbps = sp.ddr_gbps;
    disk_gbps = sp.disk_gbps;
    layer_cpu_cost = sp.cost;
    if (pcie_h2d_gbps > 0.0) drip_bw_bpus = pcie_h2d_gbps * 1000.0;
    std::fprintf(stderr, "deepseek41: layers %d..%d, host-tier CPU lane calibrated (%d/%zu layers, %d threads, %.1f MiB GPU scratch, "
                 "%.1f GB/s PCIe, %.1f GB/s DDR, %.1f GB/s disk, %.1f GB/s CPU)\n",
                 lo, hi - 1, sp.eligible, local.size(), cpu_exec->threads(), double(cpu_lane_scratch_bytes) / double(size_t(1) << 20),
                 pcie_h2d_gbps, host_ddr_gbps, disk_gbps, sp.cpu_gbps);
}

int Ds41Cuda::host_tier_layer_max_miss(int local_layer) const {
    if (!host_tier_enabled_in_bank || !host_tier || size_t(local_layer) >= layer_tier_per_chunk.size() ||
        layer_tier_per_chunk[size_t(local_layer)] <= 0)
        return 0;
    const size_t cls_blocks = host_tier->has_layer(local_layer)
        ? size_t(std::max(0, host_tier->class_active_blocks(local_layer)))
        : (size_t(host_tier->attached_chunks()) * size_t(layer_tier_per_chunk[size_t(local_layer)]));
    return int(std::max<size_t>(size_t(cfg.n_experts_used), cls_blocks / (host_tier_copy_back ? 2u : 1u)));
}

bool Ds41Cuda::host_tier_can_attach_now() const noexcept {
    if (unusable.load(std::memory_order_acquire) || !host_tier || !bank || !host_tier_fitted_once) return false;
    const int before = host_tier->attached_chunks();
    const int cap = host_tier_target_chunks;
    if (cap <= 0 || before >= cap || host_tier_min_viable_chunks > cap) return false;
    const uint64_t chunk_b = uint64_t(host_tier->chunk_bytes());
    const uint64_t local_ranks = uint64_t(std::max(1, tp ? tp->local_ranks() : 1));
    const uint64_t fit_need = uint64_t(host_tier_plan.reserve_bytes) +
                              ds41_host_tier_fit_margin(chunk_b, local_ranks, /*lazy_host_b=*/0u, /*first_fit=*/false,
                                                        host_tier_reserve_explicit);
    uint64_t avail_b = 0;
    try {
        avail_b = uint64_t(host_available_ram_bytes());
    } catch (...) {
        return false;
    }
    return ds41_host_tier_attach_chunks(before, cap, host_tier_min_viable_chunks,
                                        avail_b, fit_need, chunk_b,
                                        /*first_fit=*/false, int(local_ranks)) > 0;
}

void Ds41Cuda::fit_host_tier_for_request(size_t extra_host_need) {
    // Allow initial attach on first request; afterwards only detach under pressure on request paths
    // (re-attaching happens from drain_idle() to avoid synchronous cudaMallocHost spikes per request).
    fit_host_tier(extra_host_need, /*allow_reattach=*/!host_tier_fitted_once);
}

void Ds41Cuda::fit_host_tier(size_t extra_host_need, bool allow_reattach, int max_chunks_override) {
    if (!host_tier || !bank || !host_tier->chunks() || host_tier_min_viable_chunks > host_tier->chunks()) return;
    const uint64_t chunk_b = uint64_t(host_tier->chunk_bytes());
    // Normal prefill scratch (< 512 MiB) is already covered by reserve_bytes; only charge large multi-GB host buffers.
    const uint64_t extra = extra_host_need > chunk_b ? uint64_t(extra_host_need) : 0;
    const uint64_t need = uint64_t(host_tier_plan.reserve_bytes) + extra;
    const uint64_t local_ranks = uint64_t(std::max(1, tp ? tp->local_ranks() : 1));
    auto avail_now = [] { return uint64_t(host_available_ram_bytes()); };
    const bool first_fit = !host_tier_fitted_once;
    if (first_fit) host_tier_trim_heap();
    const int before = host_tier->attached_chunks();
    const uint64_t cur_avail = avail_now();
    // Apply per-rank headroom on initial fit (covering lazy Engram/staging/graph allocations so normal
    // first-request growth never triggers swap or a mid-run detach) and hysteresis on later re-attaches.
    const uint64_t lazy_host_b = first_fit ? (uint64_t(engram.cache_bytes()) + pf_nvme_ring_plan_bytes()) : 0u;
    const uint64_t attach_margin =
        ds41_host_tier_fit_margin(chunk_b, local_ranks, lazy_host_b, first_fit, host_tier_reserve_explicit);
    const uint64_t fit_need = need + attach_margin;
    if (first_fit && max_chunks_override >= 0)
        host_tier_target_chunks = std::min(host_tier_target_chunks, max_chunks_override);
    const int cap_chunks = host_tier_target_chunks;
    const bool want_detach = before > 0 && cur_avail < need;
    const int target_add = (!want_detach && (first_fit || allow_reattach))
        ? ds41_host_tier_attach_chunks(before, cap_chunks, host_tier_min_viable_chunks,
                                       cur_avail, fit_need, chunk_b, first_fit, int(local_ranks))
        : 0;
    const bool want_attach = target_add > 0;
    host_tier_fitted_once = true;
    if (!want_detach && !want_attach) {
        if ((first_fit || allow_reattach) && before < cap_chunks)
            host_tier_reattach_block = Ds41HostTierBlock::Ram;
        return;
    }
    // Calibrate CPU/DDR/PCIe once BEFORE cudaMallocHost pins tens of GiB of host RAM so kernel page
    // compaction / reclaim never skews the measurement or gets pushed into swap by temporary probe buffers.
    if (want_attach && !cpu_lane_calibrated) calibrate_cpu_lane_once();
    if (!drain_streams()) {
        unusable = true;
        if (tp) tp->shutdown();
        throw std::runtime_error("deepseek41: CUDA stream drain failed before fitting host expert tier");
    }
    if (host_tier_enabled_in_bank) {
        host_tier_enabled_in_bank = false;
        bank->set_host_tier(nullptr);
    }
    ds41_check(cudaDeviceSynchronize(), "draining CUDA before fitting host expert tier");
    host_tier->complete(host_tier->mark() + 1);
    const bool model_exceeds_ram =
        host_ram_bytes() > 0 && std::max(host_tier_model_experts_b, host_tier_model_total_b) > host_ram_bytes();
    HostTierAttachOutcome att{};
    size_t vram_floor_b = 0;
    if (want_detach) {
        // Release persistent prefill NVMe staging first so ~200-430 MiB returns to the OS before evicting HostTier chunks.
        pf_nvme_ring.reset();
        // Detach only if still below `need` after releasing NVMe staging; never re-attach in the same call so
        // concurrent ranks freeing chunks cannot bounce and wipe cache.
        if (avail_now() < need) {
            const uint64_t detach_target = need + chunk_b;
            for (int k = host_tier->chunks() - 1; k >= 0 && avail_now() < detach_target; --k)
                if (host_tier->attached(k)) host_tier_chunks.free(k, host_tier->detach(k));
        }
    } else {
        if (first_fit && model_exceeds_ram) {
            for (const auto & m : maps) {
                if (m) (void) m->discard_pages();
            }
        }
        size_t unbuilt_bank_b = 0;
        for (size_t ll = 0; ll < local.size(); ++ll) {
            if (!layer_slot_bytes[ll] || bank->bank_ready(int(ll))) continue;
            unbuilt_bank_b += planned_bank_bytes_for(ll, layer_planned_slots[ll]) + kExpertBankMaxPadding;
        }
        vram_floor_b = (unbuilt_bank_b <= std::numeric_limits<size_t>::max() - kDs41MinDecodeReserve)
                           ? (unbuilt_bank_b + kDs41MinDecodeReserve)
                           : std::numeric_limits<size_t>::max();
        att = host_tier_attach_chunks_loop(
            *host_tier, host_tier_chunks, cap_chunks, target_add,
            size_t(fit_need), vram_floor_b, size_t(fit_need), /*allow_thp=*/first_fit);
    }
    const int now = host_tier->attached_chunks();
    const int min_class_blocks = std::max(32, 4 * cfg.n_experts_used);
    if (now < host_tier_min_viable_chunks || size_t(std::max(0, host_tier->blocks())) < host_tier_min_blocks ||
        !host_tier->layers_viable(min_class_blocks)) {
        host_tier_detach_all(*host_tier, host_tier_chunks);
        host_tier_enabled_in_bank = false;
        host_tier_copy_back = false;
        host_tier_reattach_block = (att.vram_stopped || att.alloc_failed) ? Ds41HostTierBlock::Resource
                                                                          : Ds41HostTierBlock::Ram;
        host_tier_discard_pages->store(false, std::memory_order_relaxed);
        if (before > 0) {
            std::fprintf(stderr, "deepseek41: layers %d..%d, pinned host expert tier detached under RAM pressure (%.1f GiB reserve)\n",
                         lo, hi - 1, double(need) / double(size_t(1) << 30));
        } else if (want_attach) {
            if (att.vram_stopped) {
                std::fprintf(stderr,
                             "deepseek41: layers %d..%d, pinned host expert tier not attached (%d/%d chunks before stop; "
                             "free VRAM %.0f MiB <= %.0f MiB floor for unbuilt banks + decode reserve)\n",
                             lo, hi - 1, now, cap_chunks,
                             double(att.stop_free_vram_b) / double(size_t(1) << 20),
                             double(vram_floor_b) / double(size_t(1) << 20));
            } else {
                const char *reason = att.ram_stopped ? "RAM reserve"
                                   : (att.alloc_failed ? "chunk allocation failure" : "below viable chunk minimum");
                std::fprintf(stderr,
                             "deepseek41: layers %d..%d, pinned host expert tier not attached (%d/%d chunks; stopped by %s, %.1f GiB reserve)\n",
                             lo, hi - 1, now, cap_chunks, reason, double(need) / double(size_t(1) << 30));
            }
        }
        if (!tp || tp->world() <= 1) apply_dspark_conf(any_partial_experts, first_fit, false);
        return;
    }
    if (first_fit && local_ranks > 1) {
        // On multi-GPU, anchor steady-state re-attach ceiling to the coordinated startup attachment count so
        // serialized drain_idle() recovery stays within each rank's fair startup RAM share.
        host_tier_target_chunks = now;
    }
    host_tier_reattach_block = ds41_host_tier_reattach_block(
        now, host_tier_target_chunks, now - before, target_add,
        first_fit, att.ram_stopped, att.vram_stopped || att.alloc_failed);
    const size_t attached_bytes = size_t(now) * host_tier->chunk_bytes();
    const auto cov = host_tier->effective_coverage(host_tier_total_experts_b, host_tier_vram_bank_b);
    const Ds41HostTierMode mode = ds41_host_tier_mode(attached_bytes, cov.total_bytes, cov.vram_bytes);
    host_tier_copy_back = mode.copy_back;
    host_tier->set_frequency_admission(mode.scan_guard);
    host_tier_discard_pages->store(
        ds41_host_tier_should_discard_pages(mode.partial_ram, attached_bytes, cov.total_bytes,
                                            host_tier_model_experts_b, host_ram_bytes(), model_exceeds_ram),
        std::memory_order_relaxed);
    bank->set_host_tier(host_tier.get(), /*prefetch=*/false, /*copy_back=*/mode.copy_back,
                        /*scan_bypass=*/mode.scan_guard, /*decode_exclusive=*/mode.decode_exclusive);
    host_tier_enabled_in_bank = true;
    calibrate_cpu_lane_once();
    if (!tp || tp->world() <= 1) apply_dspark_conf(any_partial_experts, first_fit, has_fast_host_tier());
    if (now != before) {
        const char *mode_str = mode.copy_back ? ", copy-back"
                             : (mode.partial_ram ? ", partial-RAM" : (mode.scan_guard ? ", scan-guard" : ""));
        char stop_buf[96] = "";
        if (att.vram_stopped) {
            std::snprintf(stop_buf, sizeof stop_buf, "; stopped at %.0f MiB free VRAM <= %.0f MiB floor",
                          double(att.stop_free_vram_b) / double(size_t(1) << 20),
                          double(vram_floor_b) / double(size_t(1) << 20));
        }
        std::fprintf(stderr,
                     "deepseek41: layers %d..%d, pinned host expert tier %d/%d chunks (%d blocks, %.2f GiB%s, %.1f GiB reserve%s)\n",
                     lo, hi - 1, now, host_tier->chunks(), host_tier->blocks(),
                     double(attached_bytes) / double(size_t(1) << 30), mode_str,
                     double(need) / double(size_t(1) << 30), stop_buf);
    }
}

size_t Ds41Cuda::current_peer_drip_budget() const {
    return ds41_peer_drip_budget(last_relay_wait_us, drip_bw_bpus, max_layer_slot_bytes, host_tier_enabled_in_bank);
}

void Ds41Cuda::shrink_host_rows() {
    const int engram_width = engram.is_open() ? cfg.engram_cols * cfg.engram_head_dim : 0;
    const size_t base = size_t(chunk) * size_t(std::max(cfg.hc_mult * cfg.hidden, engram_width));
    const size_t pf_need = size_t(std::max(chunk, pf_window)) * size_t(std::max(cfg.hidden, engram_width));
    const size_t keep = std::max(base, pf_need);
    if (host_rows.capacity() > keep * 2) {
        host_rows.resize(keep);
        host_rows.shrink_to_fit();
        notify_memory_released(/*freed_resource=*/true);
    }
}

Ds41WorkShape Ds41Cuda::work_shape() const {
    return {
        cfg.hidden, cfg.hc_mult, cfg.ff_exp, cfg.n_experts_used, cfg.n_experts,
        cfg.head_dim, cfg.n_heads, cfg.q_lora_rank, cfg.o_groups, cfg.o_lora_rank,
        cfg.indexer_heads, cfg.indexer_top_k, block_stride,
        bank ? std::max(bank->slots(), bank->transient_scratch_slots()) : 0, chunk,
    };
}

size_t Ds41Cuda::work_bytes_for(int w, int cand_stride) const {
    Ds41WorkShape shape = work_shape();
    if (cand_stride >= 0) shape.block_stride = cand_stride;
    const size_t batch_cap = std::min<size_t>(size_t(kDs41BatchAssign), size_t(w) * size_t(cfg.n_experts_used));
    const size_t mq_x_b = (cfg.hidden % 128 == 0) ? tqllm_cuda::mmq_act_bytes(int(batch_cap), cfg.hidden) : 0;
    const size_t mq_a_b = (cfg.ff_exp % 128 == 0) ? tqllm_cuda::mmq_act_bytes(int(batch_cap), cfg.ff_exp) : 0;
    size_t a8_pf_bytes = 0;
    if (a8_exp_fmt && w > 0) {
        const int dummy = 0;
        const int bc = int(batch_cap);
        const int ms = shape.max_slots;
        const size_t act_b = ds41_align256(std::max(a8_exp_fmt->a8_act_bytes(cfg.hidden, bc),
                                                    a8_exp_fmt->a8_act_bytes(cfg.ff_exp, bc)));
        const A8ExpertRoutes r_grp{nullptr, &dummy, &dummy, bc, 1, ms, bc};
        const size_t ex_b = ms > 0
            ? ds41_align256(std::max(a8_exp_fmt->expert_a8_extra_bytes(cfg.ff_exp, cfg.hidden, r_grp, true),
                                     a8_exp_fmt->expert_a8_extra_bytes(cfg.hidden, cfg.ff_exp, r_grp, false)))
            : 0u;
        const bool any_shared = std::any_of(moe_a8_in_desc.begin(), moe_a8_in_desc.end(),
                                            [](const Mat &m) { return m.meta != nullptr; });
        const size_t sh_b = any_shared ? ds41_align256(a8_exp_fmt->a8_act_bytes(cfg.hidden, w)) : 0u;
        a8_pf_bytes = act_b + ex_b + sh_b;
    }
    return ds41_prefill_work_bytes(shape, w, mq_x_b, mq_a_b) + a8_pf_bytes;
}

void Ds41Cuda::plan_layer_major(size_t keep_free) {
    if (!bank) return;
    const size_t free = device_free_bytes();
    // Expert banks are allocated lazily on first use, so subtract their full planned footprint,
    // then add the bytes we can temporarily borrow via BankLedger during layer-major prefill.
    const size_t post_bank = free > expert_bytes ? free - expert_bytes : 0;
    const size_t margin = std::max(keep_free, kDs41PrefillMargin);
    const size_t free_headroom = post_bank > margin ? post_bank - margin : 0;

    std::vector<size_t> planned_bank_bytes(local.size(), 0);
    size_t max_temp_bank = 0;
    for (size_t l = 0; l < local.size(); ++l) {
        if (!layer_slot_bytes[l] || !layer_planned_slots[l]) continue;
        planned_bank_bytes[l] = planned_bank_bytes_for(l, layer_planned_slots[l]);
        const int temp_slots = std::min(layer_planned_slots[l], temp_bank_slots());
        max_temp_bank = std::max(max_temp_bank, planned_bank_bytes_for(l, temp_slots) + kExpertBankMaxPadding);
    }
    const size_t borrowable = ds41_borrowable_bank_bytes(planned_bank_bytes, max_temp_bank);
    const size_t avail = free_headroom + borrowable;
    int min_slots = 0;
    for (size_t l = 0; l < local.size(); ++l) {
        if (!layer_slot_bytes[l] || !layer_planned_slots[l]) continue;
        min_slots = min_slots ? std::min(min_slots, layer_planned_slots[l]) : layer_planned_slots[l];
    }
    const size_t tier_bytes =
        host_tier_enabled_in_bank
            ? size_t(host_tier->attached_chunks()) * host_tier->chunk_bytes()
            : (!host_tier_fitted_once && host_tier ? host_tier_plan.want_bytes : 0);
    const auto work_fn = [this](int w) { return work_bytes_for(w); };
    const int cap_max = int(std::min<size_t>(capacity, size_t(kDs41PlanPrefillMax)));
    const size_t work_at_max = work_fn(cap_max);
    const size_t borrow_at_max = work_at_max > free_headroom ? work_at_max - free_headroom : 0;
    const int split_world = tp ? tp->world() : 1;
    const bool model_exceeds_ram =
        host_ram_bytes() > 0 && std::max(host_tier_model_experts_b, host_tier_model_total_b) > host_ram_bytes();
    const size_t eff_total_b = host_tier
        ? host_tier->effective_coverage(host_tier_total_experts_b, 0u).total_bytes
        : host_tier_total_experts_b;
    const bool partial_or_big =
        model_exceeds_ram ||
        (host_tier && ds41_host_tier_partial_ram(tier_bytes, eff_total_b, 0u));
    const int max_win = ds41_prefill_window_limit(
        capacity, free_headroom, chunk, work_fn, cfg.n_experts, min_slots, tier_bytes, borrow_at_max,
        split_world, partial_or_big);
    const int prev_win = pf_window;
    pf_window = ds41_choose_prefill_window(avail, max_win, chunk, work_fn);
    if (pf_window != prev_win) pf_work.reset();
    if (!tp && (!host_tier_fitted_once || pf_window != prev_win)) {
        if (pf_window >= 2 * chunk)
            std::fprintf(stderr, "deepseek41: layers %d..%d, layer-major prefill window %d tokens (MMQ grouped experts)\n",
                         lo, hi - 1, pf_window);
        else
            std::fprintf(stderr, "deepseek41: layers %d..%d, layer-major prefill disabled (%.2f GiB headroom)\n",
                         lo, hi - 1, double(avail) / (size_t(1) << 30));
    }
}

void Ds41Cuda::allocate_state() {
    const int H = cfg.hidden, hc = cfg.hc_mult, D = cfg.head_dim, heads = cfg.n_heads;
    const int index_d = cfg.indexer_head_dim, index_h = cfg.indexer_heads;
    const int F = cfg.ff_exp, Fsh = F * cfg.n_expert_shared, assign = chunk * cfg.n_experts_used;
    kv_memory = make_kv_memory(s());
    swa.init(*kv_memory, hi - lo, ring_rows, swa_row_bytes);
    // Allocated here, not on first use: every rank of a split must agree on which rewinds are possible.
    // Also allocate when YOCO prefill can prune SWA rows even if the ring itself never wraps (`ring_rows == capacity`).
    const int swa_pt_rows = Ds41SwaPoints::rows(cfg.sliding_window, compress_align());
    const bool yoco_possible =
        ds41_plan_yoco_prefill(cfg.n_layer, cfg.kv_src_of, cfg.engram_layers, cfg.sliding_window,
                               int(std::min<uint32_t>(capacity, uint32_t(std::numeric_limits<int>::max()))),
                               swa_pt_rows, cluster_dspark_ring_cap, /*enable=*/true)
            .active();
    if (prompt_reuse && (uint32_t(ring_rows) < capacity || yoco_possible))
        swa_point_rows.assign(Ds41SwaPoints::kMax, std::vector<char>(
            size_t(swa_pt_rows) * size_t(hi - lo) * swa_row_bytes));
    compressed.resize(cfg.n_layer);
    pending_values.resize(cfg.n_layer);
    pending_gates.resize(cfg.n_layer);
    verify_pending_v.resize(cfg.n_layer, nullptr);
    verify_pending_g.resize(cfg.n_layer, nullptr);
    verify_pending_snap_v.resize(cfg.n_layer, nullptr);
    verify_pending_snap_g.resize(cfg.n_layer, nullptr);
    for (int l = 0; l < hi; ++l) {
        const bool owner = l >= lo && cfg.is_kv_source(l);
        const bool keys = owner || has_layer(incoming.index_keys, l);
        if (!owner && !has_layer(incoming.kv, l)) continue;
        const int ratio = cfg.compress_ratios[l];
        compressed[l].init(*kv_memory, 1, std::max(1, int(capacity) / ratio),
                           ckv_row_bytes, keys ? ik_row_bytes : 0);
        if (owner && ratio == 2) {
            pending_values[l] = alloc(D);
            pending_gates[l] = alloc(D);
            verify_pending_v[l] = alloc(size_t(kDs41VerifyMax) * D);
            verify_pending_g[l] = alloc(size_t(kDs41VerifyMax) * D);
            verify_pending_snap_v[l] = alloc(D);
            verify_pending_snap_g[l] = alloc(D);
        }
    }
    const auto win = ds41_rope_freqs(cfg, false), comp = ds41_rope_freqs(cfg, true);
    window_freq = static_cast<const float *>(upload(win.data(), win.size() * sizeof(float)));
    compressed_freq = static_cast<const float *>(upload(comp.data(), comp.size() * sizeof(float)));
    h = alloc(size_t(chunk) * hc * H);
    pre = alloc(chunk * hc); post = alloc(chunk * hc); comb = alloc(chunk * hc * hc); mix = alloc(chunk * hc * (2 + hc));
    const int mhc_rows = hc * (2 + hc);
    if (mhc_stream) {
        mhc_split_cap = size_t(mhc_rows) * 16u * size_t(kDs41VerifyMax);
        mhc_split_buf = alloc(mhc_split_cap);
    }
    main_split_cap = size_t(std::max({cfg.n_experts, mhc_rows, cfg.indexer_heads, 64})) * 16u * size_t(kDs41VerifyMax);
    main_split_buf = alloc(main_split_cap);
    x = alloc(size_t(chunk) * H); y = alloc(size_t(chunk) * H);
    qr = alloc(chunk * cfg.q_lora_rank); q = alloc(size_t(chunk) * heads * D); kv = alloc(chunk * D);
    attended = alloc(size_t(chunk) * heads * D); o_mid = alloc(chunk * cfg.o_groups * cfg.o_lora_rank);
    constexpr int kDs41MaxAttnSplits = 32;
    attn_split_cap = std::max(kDs41MaxAttnSplits, kDs41VerifyMax * std::max(1, attn_splits));
    attn_split_buf = alloc(size_t(attn_split_cap) * size_t(heads) * (size_t(D) + 2));
    group_input = alloc(size_t(chunk) * heads * D / cfg.o_groups);
    group_output = alloc(chunk * cfg.o_lora_rank);
    if (cfg.o_groups > 1) {
        std::vector<int> group_ids(static_cast<size_t>(cfg.o_groups));
        std::iota(group_ids.begin(), group_ids.end(), 0);
        o_group_ids = static_cast<const int *>(upload(group_ids.data(), group_ids.size() * sizeof(int)));
        for (int vn = 2; vn <= kDs41VerifyMax; ++vn) {
            const auto dm = ds41_build_oa_group_dmap(cfg.o_groups, vn);
            o_group_dmaps[size_t(vn)] = static_cast<const int *>(upload(dm.data(), dm.size() * sizeof(int)));
        }
    }
    const int engram_width = engram.is_open() ? cfg.engram_cols * cfg.engram_head_dim : 0;
    if (engram_width) {
        engram_input = alloc(size_t(chunk) * engram_width);
        engram_output = alloc(size_t(chunk) * (hc + 1) * H);
        pinned_engram = alloc_host<float>(std::max<size_t>(1, cfg.engram_layers.size()) *
                                          engram_pin_toks() * size_t(engram_width));
        engram_prefetch = std::make_unique<Ds41EngramPrefetcher>(&engram);
        history.reserve(cfg.engram_ngram_size - 1);
    }
    if (lo == 0) pinned_embed = alloc_host<float>(size_t(kDs41VerifyMax) * size_t(hc) * H);
    host_rows.resize(size_t(chunk) * std::max(hc * H, engram_width));
    latent = alloc(chunk * D); comp_values = alloc(chunk * D); comp_gates = alloc(chunk * D);
    ik = alloc(chunk * index_d); iq = alloc(size_t(chunk) * index_h * index_d); iw = alloc(chunk * index_h);
    index_scores = alloc(size_t(index_group) * max_compressed);
    block_max = alloc(size_t(index_group) * block_stride);
    candidates = alloc<uint8_t>(size_t(chunk) * block_stride);
    topk_ids = alloc<int>(chunk * cfg.indexer_top_k); topk_counts = alloc<int>(chunk);
    route_scores = alloc(chunk * cfg.n_experts); route_weights = alloc(assign);
    expert_ids = alloc<int>(assign); host_experts.resize(assign);
    decode_asg_ids = alloc<int>(cfg.n_experts_used);
    pinned_experts = alloc_host<int>(size_t(std::max(chunk, kDs41VerifyMax)) * size_t(cfg.n_experts_used));
    pinned_slots = alloc_host<int>(std::max<size_t>(1, local.size()) * size_t(cfg.n_experts_used));
    pinned_asg = alloc_host<int>(std::max<size_t>(1, local.size()) * size_t(cfg.n_experts_used));
    const size_t dmap_tok = size_t(std::max(chunk, kDs41VerifyMax));
    const size_t dmap_ints = 2u * dmap_tok * size_t(cfg.n_experts_used) * size_t(kDs41VerifyDedupStride);
    verify_dmap = alloc<int>(dmap_ints);
    pinned_dmap = alloc_host<int>(dmap_ints);
    pinned_pos = alloc_host<int>(1);
    d_pos = alloc<int>(1);
    decode_graphs.resize(local.size());
    shared = alloc(size_t(chunk) * H);
    const size_t f_scratch = std::max(size_t(chunk) * Fsh, size_t(assign) * F);
    gate_f = alloc(f_scratch); up_f = alloc(f_scratch); act_f = alloc(f_scratch); down_f = alloc(size_t(assign) * H);
    // Allocate gate_b and up_b contiguously so formats with one-pass paired gate/up (e.g. X3) can address up_b - gate_b.
    gate_b = alloc<__nv_bfloat16>(2 * size_t(assign) * F);
    up_b = gate_b + size_t(assign) * F;
    down_b = alloc<__nv_bfloat16>(size_t(assign) * H);
    decode_tmp_b = alloc<__nv_bfloat16>(size_t(cfg.n_experts_used) * H);
    expert_input = alloc<__half>(size_t(chunk) * H); expert_act = alloc<__half>(size_t(assign) * F);
    input_half_elems = std::max(
        size_t(chunk) * std::max({hc * H, engram_width, Fsh, cfg.o_groups * cfg.o_lora_rank,
                                  cfg.q_lora_rank, heads * D / cfg.o_groups}),
        size_t(std::min<uint32_t>(capacity, kDs41VerifyMax)) * size_t(heads) * size_t(D));
    input_half = alloc<__half>(input_half_elems);
    size_t dequant = 0;
    const int dense_a8_n = std::max({chunk, kDs41VerifyMax, 512});
    auto consider_dense = [&](const Mat &m) {
        if (!m.fmt) return;
        if (m.fmt->has_a8()) {
            a8_dense_ws_bytes = std::max(a8_dense_ws_bytes, m.fmt->a8_workspace_bytes(m, dense_a8_n, false));
            return;
        }
        dequant = std::max(dequant, size_t(m.rows) * size_t(m.cols));
    };
    consider_dense(head.mat);
    for (const auto &w : local) {
        for (const Mat *m : {&w.attn.fn.mat, &w.ffn.fn.mat, &w.router.mat,
                            &w.qa.mat, &w.qb.mat, &w.kv.mat, &w.oa.mat, &w.ob.mat, &w.engram.mat,
                            &w.compressor.mat, &w.compressor_gate.mat, &w.ik.mat, &w.iq.mat, &w.iw.mat,
                            &w.shared_gate.mat, &w.shared_up.mat, &w.shared_down.mat})
            consider_dense(*m);
        for (const Mat &gm : w.oa.groups) consider_dense(gm);
        if (const WeightFormat *fmt = oa_grouped_a8_fmt(w))
            a8_dense_ws_bytes = std::max(
                a8_dense_ws_bytes, fmt->grouped_slices_a8_workspace_bytes(w.oa.groups.data(), cfg.o_groups, dense_a8_n));
    }
    if (cfg.n_experts > 0 && cfg.hidden >= 1024 && cfg.ff_exp >= 1024)
        dequant = std::max(dequant, size_t(cfg.hidden) * size_t(cfg.ff_exp));
    dequant_half_elems = ds41_align256(dequant);
    dequant_half = alloc<__half>(dequant_half_elems);

    bool any_i8_eligible = false;
    bool any_i8_auto_worthy = false;
    size_t cand_max_w = 0;
    int cand_max_rows = 0, cand_max_k = 0;
    auto consider_i8 = [&](const Mat &m) {
        const auto path = dense_i8_path(m);
        if (path == Ds41DenseI8Path::None) return;
        any_i8_eligible = true;
        if (m.fmt && ds41_dense_i8_auto_worthy(path, m.fmt->has_gemm())) any_i8_auto_worthy = true;
        cand_max_w = std::max(cand_max_w, size_t(m.rows) * size_t(m.cols));
        cand_max_rows = std::max(cand_max_rows, m.rows);
        cand_max_k = std::max(cand_max_k, m.cols);
    };
    for (const auto &w : local) {
        for (const Mat *m : {&w.qa.mat, &w.kv.mat, &w.qb.mat, &w.oa.mat, &w.ob.mat,
                             &w.shared_gate.mat, &w.shared_up.mat}) {
            consider_i8(*m);
        }
        for (const Mat &gm : w.oa.groups) consider_i8(gm);
    }
    const bool i8_default_on = tqllm_cuda::Int8Gemm::default_on();
    const bool use_i8_dense = reference_quant && ds41_use_prefill_int8(
        prefill_int8_opt, tqllm_cuda::Int8Gemm::supported(), i8_default_on, any_i8_auto_worthy);
    int i8_max_k = 0;
    if (use_i8_dense) {
        i8_max_w = cand_max_w;
        i8_max_rows = cand_max_rows;
        i8_max_k = cand_max_k;
    }
    if (any_i8_eligible && reference_quant && prefill_int8_opt == 0) {
        std::fprintf(stderr, "deepseek41: layers %d..%d, dense INT8 prefill disabled (--prefill-int8 off); using FP16 path\n",
                     lo, hi - 1);
    } else if (any_i8_eligible && reference_quant && prefill_int8_opt < 0 && !any_i8_auto_worthy && i8_default_on) {
        std::fprintf(stderr,
                     "deepseek41: layers %d..%d, dense INT8 prefill off by default for this weight format (pass --prefill-int8 on to enable)\n",
                     lo, hi - 1);
    }
    if (use_i8_dense && i8_max_w > 0 && i8_max_rows > 0 && i8_max_k > 0 && capacity >= 64u && dequant_half != nullptr) {
        constexpr size_t kDs41BlasWsBytes = size_t(32) << 20;
        void *ws_ptr = nullptr;
        ds41_check(cudaMalloc(&ws_ptr, kDs41BlasWsBytes), "allocating shared cuBLAS/cuBLASLt workspace");
        blas_ws_owner.reset(ws_ptr);
        if (cublasSetWorkspace(blas.get(), ws_ptr, kDs41BlasWsBytes) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("deepseek41: binding cuBLAS workspace failed");
        const int i8_max_tok = int(std::min<size_t>(size_t(capacity), 1024u));
        const size_t att_stride = size_t(heads) * size_t(D);
        const size_t target_x = std::max(size_t(i8_max_tok) * size_t(i8_max_k),
                                         size_t(std::min<uint32_t>(capacity, 512u)) * att_stride);
        const size_t i8_max_x = std::max(size_t(chunk) * size_t(i8_max_k), std::min(target_x, size_t(16) << 20));
        const size_t sh_stride = (size_t(std::max(1, Fsh)) + 63u) & ~size_t(63u);
        const size_t sw_elems = std::max<size_t>(size_t(i8_max_rows), 2u * sh_stride);
        i8_sw = alloc<float>(sw_elems);
        i8_ext_sx_cap = std::max<size_t>(
            size_t(kDs41PlanPrefillMax),
            size_t(std::max(1, cfg.o_groups)) * size_t(kDs41PlanAttnChunk));
        i8_ext_sx = alloc<float>(i8_ext_sx_cap);
        i8_ext_sx2 = alloc<float>(i8_ext_sx_cap);
        i8_gemm = std::make_unique<tqllm_cuda::Int8Gemm>();
        i8_gemm->init(i8_max_w, i8_max_x, i8_max_rows, i8_max_tok,
                      reinterpret_cast<int8_t *>(dequant_half), ws_ptr, kDs41BlasWsBytes);
        std::fprintf(stderr,
                     "deepseek41: layers %d..%d, dense INT8 prefill enabled (per-row x per-token scales; --prefill-int8 off for FP16)\n",
                     lo, hi - 1);
    }
    if (hi == cfg.n_layer) scores = alloc(size_t(kDs41VerifyMax) * size_t(cfg.vocab));
    else if (lo == 0) scores = alloc(cfg.vocab);
    next_token = alloc<int>(kDs41VerifyMax);
    next_tokens_host = alloc_host<int>(kDs41VerifyMax);
}

EngineMemory Ds41Cuda::memory_report() const {
    EngineMemory m;
    m.kv_device = swa.pool->bytes(KvTier::device);
    for (const auto &cache : compressed)
        if (cache.pool) m.kv_device += cache.pool->bytes(KvTier::device);
    if (dspark) m.kv_device += dspark->kv_device_bytes();
    return m;
}

namespace {
struct Ds41CostBreakdown {
    std::vector<uint64_t> non_expert;
    std::vector<uint64_t> exp_slot;
    std::vector<uint64_t> exp_mean;
    std::vector<uint64_t> exp_full;
    uint64_t head_bytes = 0;
};

Ds41CostBreakdown ds41_cost_breakdown(const GgufFile &g, const Ds41Config &cfg, uint32_t context,
                                      bool reference_quant) {
    const uint64_t row = sizeof(float) * uint64_t(cfg.head_dim);
    const bool fp4_kv = reference_quant && (cfg.head_dim % 32) == 0 && (cfg.indexer_head_dim % 32) == 0;
    const uint64_t swa_row = fp4_kv ? sizeof(__half) * uint64_t(cfg.head_dim) : row;
    const uint64_t comp_row = fp4_kv
                                  ? uint64_t(tqllm_cuda::ds41_fp4_row_bytes(cfg.head_dim, 16) +
                                             tqllm_cuda::ds41_fp4_row_bytes(cfg.indexer_head_dim, 32))
                                  : row + sizeof(float) * uint64_t(cfg.indexer_head_dim);
    const uint64_t swa_rows = uint64_t(ds41_swa_ring_rows(context, cfg.sliding_window, kDs41Chunk, /*prompt_reuse=*/true));
    Ds41CostBreakdown out;
    out.non_expert.assign(cfg.n_layer, swa_row * swa_rows);
    out.exp_slot.assign(cfg.n_layer, 0);
    out.exp_mean.assign(cfg.n_layer, 0);
    out.exp_full.assign(cfg.n_layer, 0);
    for (const auto &[name, tensor] : g.tensors) {
        if (name == "output.weight") {
            out.head_bytes = tensor.bytes;
            continue;
        }
        if (name.compare(0, 4, "blk.") != 0 || name.find("_vl.") != std::string::npos) continue;
        const int layer = std::stoi(name.substr(4));
        if (layer >= 0 && layer < cfg.n_layer) {
            const bool banked_exp = name.find("_exps.weight") != std::string::npos &&
                                    !use_float_expert_layer(g, layer, reference_quant);
            const auto slot = banked_exp ? bank_slot_bytes(tensor) : 0;
            if (slot) out.exp_slot[layer] += slot;
            else out.non_expert[layer] += tensor.bytes;
        }
    }
    for (int l = 0; l < cfg.n_layer; ++l) {
        if (cfg.is_kv_source(l))
            out.non_expert[l] += uint64_t(context / cfg.compress_ratios[l]) * comp_row;
        if (!out.exp_slot[l]) continue;
        const std::string prefix = "blk." + std::to_string(l) + ".";
        std::array<const GgufTensor *, 3> ts{nullptr, nullptr, nullptr};
        std::array<uint64_t, 3> ub{0u, 0u, 0u};
        bool ok = true;
        for (int p = 0; p < 3; ++p) {
            const auto it = g.tensors.find(prefix + kGlmExpertProjection[p]);
            if (it == g.tensors.end()) { ok = false; break; }
            ts[size_t(p)] = &it->second;
            ub[size_t(p)] = uint64_t(bank_slot_bytes(it->second));
        }
        const auto sz = ok ? build_gguf_sized_slots(ts, ub, cfg.n_experts, cfg.n_experts_used) : nullptr;
        out.exp_full[l] = sz ? uint64_t(sz->bytes(cfg.n_experts)) : (out.exp_slot[l] * uint64_t(cfg.n_experts));
        out.exp_mean[l] = cfg.n_experts > 0 ? std::max<uint64_t>(1u, out.exp_full[l] / uint64_t(cfg.n_experts)) : out.exp_slot[l];
    }
    return out;
}
}  // namespace

std::vector<uint64_t> ds41_split_costs(const GgufFile &g, const Ds41Config &cfg, uint32_t context,
                                       uint64_t total_free_budget, bool reference_quant) {
    auto bd = ds41_cost_breakdown(g, cfg, context, reference_quant);
    const uint64_t non_expert_bytes = std::accumulate(bd.non_expert.begin(), bd.non_expert.end(), uint64_t(0));
    const uint64_t mean_bytes_sum = std::accumulate(bd.exp_mean.begin(), bd.exp_mean.end(), uint64_t(0));
    const uint64_t bank_slots =
        ds41_split_elastic_slots(total_free_budget, non_expert_bytes, mean_bytes_sum, cfg.n_experts_used, cfg.n_experts);
    for (int l = 0; l < cfg.n_layer; ++l) bd.non_expert[l] += bd.exp_mean[l] * bank_slots;
    return bd.non_expert;
}

Ds41TargetVram ds41_target_vram_bytes(const GgufFile &g, const Ds41Config &cfg, uint32_t context, bool reference_quant) {
    const auto bd = ds41_cost_breakdown(g, cfg, context, reference_quant);
    Ds41TargetVram out;
    out.non_expert_bytes = std::accumulate(bd.non_expert.begin(), bd.non_expert.end(), uint64_t(0));
    out.head_bytes = bd.head_bytes;
    out.routed_expert_bytes = std::accumulate(bd.exp_full.begin(), bd.exp_full.end(), uint64_t(0));
    out.max_expert_slot_bytes = bd.exp_slot.empty() ? 0 : *std::max_element(bd.exp_slot.begin(), bd.exp_slot.end());
    out.total_tensor_bytes = ds41_gguf_tensor_bytes(g);
    if (cfg.n_layer > 0) {
        int banked_layers = 0, cpu_ok_layers = 0;
        bool all_tileable = has_mma_m16n8() && (cfg.hidden % 128) == 0 && (cfg.ff_exp % 128) == 0;
        for (int l = 0; l < cfg.n_layer; ++l) {
            const std::string prefix = "blk." + std::to_string(l) + ".";
            const auto ig = g.tensors.find(prefix + kGlmExpertProjection[0]);
            const auto iu = g.tensors.find(prefix + kGlmExpertProjection[1]);
            const auto id = g.tensors.find(prefix + kGlmExpertProjection[2]);
            if (ig == g.tensors.end() || iu == g.tensors.end() || id == g.tensors.end()) continue;
            if (use_float_expert_layer(g, l, reference_quant)) continue;
            const WeightFormat *wfs[3] = {};
            size_t st[3] = {}, ax[3] = {};
            const GgufTensor *ts[3] = {&ig->second, &iu->second, &id->second};
            bool lay_ok = true;
            for (int p = 0; p < 3; ++p) {
                if (!expert_proj_layout(*ts[p], wfs[p], st[p], ax[p])) { lay_ok = false; break; }
                const int bpb = tqllm_cuda::tiled_block_bytes(wfs[p]->expert_kernel_id());
                const int cols = int(ts[p]->ne[0]), rows = int(ts[p]->ne[1]);
                if (bpb <= 0 || (rows % 16) != 0 || (cols % 128) != 0) all_tileable = false;
            }
            if (!lay_ok) continue;
            ++banked_layers;
            HostTierCpuLayerDesc d{};
            d.gate_type = ts[0]->type; d.up_type = ts[1]->type; d.down_type = ts[2]->type;
            d.piece[0] = st[0]; d.piece[1] = ax[0];
            d.piece[2] = st[1]; d.piece[3] = ax[1];
            d.piece[4] = st[2]; d.piece[5] = ax[2];
            if (HostTierCpuExec::supports_layer(d, cfg.hidden, cfg.ff_exp)) ++cpu_ok_layers;
        }
        const bool formats_ok = banked_layers > 0 && cpu_ok_layers * 2 >= banked_layers;
        out.cpu_lane_supported = formats_ok && !all_tileable;
        out.cpu_lane_tileable = formats_ok && all_tileable;
    }
    return out;
}

bool ds41_dspark_gpu_experts_supported(const Ds41DsparkSplitInfo &info) {
    if (info.routed_expert_types.empty()) return false;
    for (uint32_t t : info.routed_expert_types) {
        const WeightFormat *ef = expert_weight_format(t);
        const WeightFormat *rf = ef ? ef->runtime_expert_format() : nullptr;
        if (!rf || !rf->has_expert_matvec()) return false;
    }
    return true;
}

std::unique_ptr<Engine> make_ds41_engine(const GgufFile &g, Ds41Config cfg, uint32_t context, LayerRange range,
                                        std::shared_ptr<TpComm> comm, size_t budget, bool quant,
                                        size_t keep_free, size_t *planned_experts, bool prompt_reuse,
                                        size_t host_avail, const std::string &draft_model, bool dspark_cpu_experts,
                                        int prefill_int8) {
    require_bf16("DeepSeek-V4.1");
    ds41_validate_schema(g, cfg);
    const double limit = g.num("deepseek41.context_length", 1048576);
    if (!context || context > limit || context > 1048576 || range.lo >= range.hi || range.hi > uint32_t(cfg.n_layer))
        throw std::invalid_argument("deepseek41: invalid context or layer range");
    if ((!comm && (range.lo != 0 || range.hi != uint32_t(cfg.n_layer))) || cfg.head_dim > 2048 ||
        cfg.hc_mult > 16 || cfg.n_experts > 1024 || cfg.n_experts_used > 64)
        throw std::invalid_argument("deepseek41: geometry is outside the CUDA kernel limits");
    if (quant && (cfg.head_dim % 32 || cfg.indexer_head_dim % 32 || (cfg.n_heads / cfg.o_groups * cfg.head_dim) % 32))
        throw std::invalid_argument("deepseek41: CUDA activation quantization requires 32-element alignment");
    auto engine = std::make_unique<Ds41Cuda>(g, std::move(cfg), context, range, std::move(comm), budget, quant,
                                             keep_free, prompt_reuse, host_avail, draft_model, dspark_cpu_experts,
                                             prefill_int8);
    if (planned_experts) *planned_experts = engine->expert_bytes;
    return engine;
}

void ds41_calibrate_cpu_lane(Engine &engine) {
    auto *ds = dynamic_cast<Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_calibrate_cpu_lane called on non-ds41 engine");
    ds->calibrate_cpu_lane_once();
}

Ds41HostTierBudget ds41_host_tier_budget(const Engine &engine) {
    const auto *ds = dynamic_cast<const Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_host_tier_budget called on non-ds41 engine");
    Ds41HostTierBudget out{};
    out.avail_bytes = uint64_t(host_available_ram_bytes());
    out.lazy_host_bytes = uint64_t(ds->engram.cache_bytes()) + ds->pf_nvme_ring_plan_bytes();
    if (ds->host_tier_reserve_explicit) out.flags |= kDs41HostTierBudgetExplicitReserve;
    if (!ds->host_tier || !ds->host_tier->chunks() || ds->host_tier_min_viable_chunks > ds->host_tier->chunks())
        return out;
    out.planned_chunks = int32_t(ds->host_tier->chunks());
    out.min_viable_chunks = int32_t(ds->host_tier_min_viable_chunks);
    out.reserve_bytes = uint64_t(ds->host_tier_plan.reserve_bytes);
    out.chunk_bytes = uint64_t(ds->host_tier->chunk_bytes());
    out.host_cap_bytes = uint64_t(ds->host_tier_plan.host_cap_bytes);
    return out;
}

void ds41_fit_host_tier(Engine &engine, int max_chunks, int explicit_reserve_override) {
    auto *ds = dynamic_cast<Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_fit_host_tier called on non-ds41 engine");
    if (explicit_reserve_override >= 0) ds->host_tier_reserve_explicit = (explicit_reserve_override != 0);
    ds->fit_host_tier(/*extra_host_need=*/0, /*allow_reattach=*/true, max_chunks);
    ds->plan_layer_major(ds->decode_keep_free);
}

int ds41_prefill_window(const Engine &engine) {
    const auto *ds = dynamic_cast<const Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_prefill_window called on non-ds41 engine");
    return ds->pf_window;
}

bool ds41_has_partial_experts(const Engine &engine) {
    const auto *ds = dynamic_cast<const Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_has_partial_experts called on non-ds41 engine");
    return ds->any_partial_experts;
}

bool ds41_has_fast_host_tier(const Engine &engine) {
    const auto *ds = dynamic_cast<const Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_has_fast_host_tier called on non-ds41 engine");
    return ds->has_fast_host_tier();
}

void ds41_sync_dspark_conf(Engine &engine, bool cluster_any_partial, bool cluster_fast_host_tier) {
    auto *ds = dynamic_cast<Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_sync_dspark_conf called on non-ds41 engine");
    ds->apply_dspark_conf(cluster_any_partial, /*log_threshold=*/true, cluster_fast_host_tier);
}

void ds41_set_prefill_window(Engine &engine, int window) {
    auto *ds = dynamic_cast<Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_set_prefill_window called on non-ds41 engine");
    const int clamped = std::min(ds->pf_window, std::max(0, window));
    const int next_win = clamped >= 2 * ds->chunk ? (clamped / ds->chunk) * ds->chunk : 0;
    if (next_win != ds->pf_window) ds->pf_work.reset();
    ds->pf_window = next_win;
    if (ds->pf_window >= 2 * ds->chunk)
        std::fprintf(stderr, "deepseek41: layers %d..%d, layer-major prefill window %d tokens (MMQ grouped experts)\n",
                     ds->lo, ds->hi - 1, ds->pf_window);
}

void ds41_force_prefill_borrow(Engine &engine, bool on, int temp_slots) {
    auto *ds = dynamic_cast<Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_force_prefill_borrow called on non-ds41 engine");
    ds->force_borrow = on;
    ds->force_temp_slots = std::max(0, temp_slots);
}

int ds41_bank_capacity(const Engine &engine, int layer) {
    const auto *ds = dynamic_cast<const Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_bank_capacity called on non-ds41 engine");
    const int l = layer - ds->lo;
    if (!ds->bank || l < 0 || layer >= ds->hi || !ds->bank->bank_ready(l)) return 0;
    return ds->bank->slots(l);
}

}  // namespace tqllm
