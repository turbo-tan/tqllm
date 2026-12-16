#include "ds41_cuda_impl.hpp"
#include "ds41_dspark.hpp"
#include "ds41_fp4_kv.cuh"

#include "debug.hpp"
#include "dequant.hpp"
#include "device_caps.hpp"
#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "expert_bank_plan.hpp"
#include "quant_kernels.cuh"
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

bool float_expert(uint32_t type) {
    return type == GGML_F32 || type == GGML_MXFP4;
}

size_t elements(const GgufTensor &t) {
    return std::accumulate(t.ne.begin(), t.ne.end(), size_t(1), std::multiplies<>());
}

// Resolve expert bank layout (stride + aux_stride) for one projection tensor; false when unsupported.
bool expert_proj_layout(const GgufTensor &t, const WeightFormat *&wf, size_t &stride, size_t &aux_stride) {
    wf = nullptr;
    stride = 0;
    aux_stride = 0;
    if (t.type != GGML_IQ1_S && t.type != GGML_IQ2_XXS && t.type != GGML_X3) return false;
    wf = expert_weight_format(t.type);
    if (!wf || t.ne.size() < 2) return false;
    const int cols = int(t.ne[0]), rows = int(t.ne[1]);
    if (t.ne.size() == 3 && t.ne[2] && (t.bytes % t.ne[2]) == 0 &&
        wf->expert_slot_layout(t.type, rows, cols, size_t(t.bytes / t.ne[2]), stride))
        return stride != 0;
    const size_t row = wf->row_bytes(cols);
    if (!row) return false;
    stride = row * size_t(rows);
    aux_stride = wf->aux_row_bytes(cols) * size_t(rows);
    return stride != 0;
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
                   size_t shared_host_avail, const std::string &draft_model, bool dspark_cpu_experts)
    : cfg(std::move(config)), capacity(ctx), lo(int(range.lo)), hi(int(range.hi)),
      tp(std::move(comm)), reference_quant(quant), prompt_reuse(reuse),
      compact_ckv(quant && (cfg.head_dim % 32 == 0) && (cfg.indexer_head_dim % 32 == 0)),
      swa_row_bytes(compact_ckv ? size_t(cfg.head_dim) * sizeof(__half) : size_t(cfg.head_dim) * sizeof(float)),
      ckv_row_bytes(compact_ckv ? tqllm_cuda::ds41_fp4_row_bytes(cfg.head_dim, 16) : size_t(cfg.head_dim) * sizeof(float)),
      ik_row_bytes(compact_ckv ? tqllm_cuda::ds41_fp4_row_bytes(cfg.indexer_head_dim, 32)
                               : size_t(cfg.indexer_head_dim) * sizeof(float)),
      chunk(int(std::min<uint32_t>(ctx, kDs41Chunk))),
      // The window for the first query must survive bulk writes for the rest of the chunk, plus slack for prefix reuse.
      ring_rows(std::min<int64_t>(ctx, int64_t(cfg.sliding_window) + std::max(chunk - 1, kDs41PrefixSlack))),
      max_compressed(std::any_of(cfg.compress_ratios.begin(), cfg.compress_ratios.end(),
                                [](int ratio) { return ratio == 1; }) ? int(ctx) : int(ctx / 2)),
      block_stride(cfg.candidate_block_size > 0 && max_compressed > 0
                       ? int((size_t(max_compressed) - 1) / size_t(cfg.candidate_block_size) + 1)
                       : 0),
      incoming(ds41_cut(cfg, lo)), outgoing(ds41_cut(cfg, hi)),
      index_group(std::min(chunk, kDs41IndexGroup)),
      sm_count(std::max(1, device_caps().sm_count)),
      attn_splits(ds41_attn_splits(cfg.n_heads, sm_count, compact_ckv && has_mma_m16n8())) {
    eos_id = uint32_t(g.num("tokenizer.ggml.eos_token_id", 1));
    if (eos_id >= vocab()) throw std::invalid_argument("deepseek41: invalid EOS token");
    default_suffix_draft = ds41_parse_suffix_draft_env(std::getenv("TQLLM_DS41_SUFFIX_DRAFT"));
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
    }
    if (tp && tp->world() > 1) {
        struct DraftSync { int32_t suffix_draft; int32_t conf_ppm; int32_t dspark_slots; };
        const int32_t conf_ppm = dspark_conf_env < 0.0f ? -1 : int32_t(std::lround(double(dspark_conf_env) * 1e6));
        const DraftSync mine{int32_t(default_suffix_draft), conf_ppm, int32_t(dspark_max_slots)};
        std::vector<DraftSync> all(static_cast<size_t>(tp->world()));
        tp->ctl_all_gather(&mine, all.data(), sizeof mine);
        for (int r = 0; r < tp->world(); ++r) {
            if (all[size_t(r)].suffix_draft != mine.suffix_draft)
                throw std::invalid_argument(
                    "deepseek41: all layer-split ranks must use the same TQLLM_DS41_SUFFIX_DRAFT");
            if (all[size_t(r)].conf_ppm != mine.conf_ppm)
                throw std::invalid_argument(
                    "deepseek41: all layer-split ranks must use the same TQLLM_DS41_DSPARK_CONF");
        }
        dspark_max_slots = all[size_t(tp->world() - 1)].dspark_slots;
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
    make_event(pos_ev, "creating decode position CUDA event");
    make_event(rows_done, "creating prefill row upload event");
    cublasHandle_t new_blas = nullptr;
    if (cublasCreate(&new_blas) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("deepseek41: creating cuBLAS handle failed");
    blas.reset(new_blas);
    if (cublasSetStream(blas.get(), s()) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("deepseek41: binding cuBLAS stream failed");
    load_weights(g);
    if (std::any_of(local.begin(), local.end(), [](const Ds41Layer &w) { return w.attn.raw_f32() || w.ffn.raw_f32(); })) {
        make_stream(mhc_stream, "creating mHC CUDA stream");
        make_event(mhc_ready, "creating mHC ready event");
        make_event(mhc_done, "creating mHC done event");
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
            cpu_exp = ds41_should_offload_dspark_experts(
                sinfo.cpu_offload_supported, sinfo.vram_bytes, sinfo.routed_expert_bytes,
                target_vram.routed_expert_bytes, avail_for_target, initial_host_avail);
        }
        dspark = std::make_unique<Ds41Dspark>(*dspark_file, std::move(dspark_cfg), cfg, embedding,
                                              *kv_memory, reference_quant, s(), cpu_exp);
        if (dspark->cpu_experts_enabled()) {
            const size_t cpu_b = dspark->cpu_experts_bytes();
            initial_host_avail = initial_host_avail > cpu_b ? (initial_host_avail - cpu_b) : 0;
        }
        dspark_file.reset();
    }
    setup_experts(g, expert_budget, keep_free);
    apply_dspark_conf(any_partial_experts, !tp || tp->world() <= 1);
    plan_layer_major(keep_free);
    synchronize();
    route_trace.open(debug_cstr("ds41_route_trace"),
                     {cfg.n_layer, cfg.n_experts, cfg.n_experts_used, lo, hi, cfg.hidden, cfg.ff_exp},
                     tp ? tp->rank() : -1);
}

bool Ds41Cuda::drain_streams() noexcept {
    // A failed launch/record/wait can leave the side stream outside the main stream's fence.
    const auto main = cudaStreamSynchronize(s());
    const auto side = mhc_stream ? cudaStreamSynchronize(mhc_stream.get()) : cudaSuccess;
    if (main == cudaSuccess && side == cudaSuccess) return true;
    std::fprintf(stderr, "deepseek41: stream drain failed (main: %s, mHC: %s)\n",
                 cudaGetErrorString(main), cudaGetErrorString(side));
    return false;
}

Ds41Cuda::~Ds41Cuda() {
    drain_streams();
    dspark.reset();
    decode_graphs.clear();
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
        for (int k = host_tier->chunks() - 1; k >= 0; --k) {
            if (char *m = host_tier->release_chunk_noexcept(k)) (void) cudaFreeHost(m);
        }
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
                            const Upload &put, cudaStream_t stream, const char *err_prefix) {
    const auto &t = g.tensors.at(name);
    auto raw = g.read(t);
    const int cols = int(t.ne[0]);
    const int rows = int(elements(t) / size_t(cols));
    Ds41Matrix result;
    if (t.type == GGML_F32) {
        result.mat = {put(raw.data(), raw.size()), GGML_F32, rows, cols};
    } else {
        const auto *format = weight_format(t.type);
        if (!format) throw std::runtime_error(std::string(err_prefix) + ": no CUDA weight format for " + name);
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
    if (g.tensors.count(prefix + ".slice.0.weight")) {
        Ds41Matrix result;
        result.groups.reserve(size_t(groups));
        for (int grp = 0; grp < groups; ++grp) {
            result.groups.push_back(
                ds41_load_matrix(g, prefix + ".slice." + std::to_string(grp) + ".weight", 1, allow_tile_dense,
                                 put, stream, err_prefix).mat);
        }
        if (groups == 1) result.mat = result.groups.front();
        return result;
    }
    return ds41_load_matrix(g, prefix + ".weight", groups, allow_tile_dense, put, stream, err_prefix);
}

void Ds41Cuda::apply_dspark_conf(bool any_partial, bool log_threshold) {
    if (!dspark) return;
    dspark_policy.configure(any_partial, dspark_conf_env);
    dspark->set_policy(dspark_policy);
    if (log_threshold) {
        if (dspark_policy.is_auto()) {
            std::fprintf(stderr, "deepseek41 dspark: survival policy slot0>=%.2f cum>=%.2f (%s)\n",
                         double(dspark_policy.slot0_threshold()), double(dspark_policy.active_threshold()),
                         any_partial ? "auto/partial-VRAM" : "auto/full-VRAM");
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
    if (std::any_of(cfg.engram_layers.begin(), cfg.engram_layers.end(), [&](int l) { return l >= lo && l < hi; }))
        engram.open(g, "per_layer_token_embd.weight");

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
        w.oa = ds41_load_grouped_matrix(g, p + "attn_output_a", cfg.o_groups, /*allow_tile_dense=*/true,
                                        put, s(), "deepseek41");
        w.ob = matrix(p + "attn_output_b.weight");
        w.qa_norm = vector(p + "attn_q_a_norm.weight");
        w.kv_norm = vector(p + "attn_kv_a_norm.weight");
        w.sinks = vector(p + "attn_sinks.weight");
        if (cfg.is_kv_source(l)) {
            w.compressor = matrix(p + "attn_compressor_kv.weight");
            if (cfg.compress_ratios[l] == 2) w.compressor_gate = matrix(p + "attn_compressor_gate.weight");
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
            w.shared_gate = matrix(p + "ffn_gate_shexp.weight");
            w.shared_up = matrix(p + "ffn_up_shexp.weight");
            w.shared_down = matrix(p + "ffn_down_shexp.weight");
        }
    }
}

void Ds41Cuda::setup_experts(const GgufFile &g, size_t budget, size_t keep_free) {
    struct ExpertProj {
        const MappedGguf *map = nullptr;
        std::function<std::vector<char>(uint64_t)> make_slice;
        std::string name;
        uint32_t type = 0;
        const WeightFormat *wf = nullptr;
        int rows = 0, cols = 0;
        size_t stride = 0, aux_stride = 0;
        int tile_bpb = 0;
    };
    std::vector<size_t> slot_bytes(local.size());
    std::map<std::string, const MappedGguf *> shard;
    auto projs = std::make_shared<std::vector<std::array<ExpertProj, 3>>>(local.size());
    std::vector<std::tuple<const WeightFormat *, int, int>> warmed;
    bool any_mmq = false;
    bool all_banked_tileable = has_mma_m16n8() && (cfg.hidden % 128) == 0 && (cfg.ff_exp % 128) == 0;
    bool tier_ok = true;
    for (int l = lo; l < hi; ++l) {
        const int ll = l - lo;
        const std::string prefix = "blk." + std::to_string(l) + ".";
        const bool fp32 = float_expert(g.tensors.at(prefix + kGlmExpertProjection[0]).type);
        for (int p = 0; p < 3; ++p) {
            const std::string tname = prefix + kGlmExpertProjection[p];
            const auto &t = g.tensors.at(tname);
            if (fp32 && float_expert(t.type)) {
                auto raw = g.read(t);
                std::vector<float> values(elements(t));
                dequantize_host_rows(t.type, raw.data(), values.data(), values.size() / t.ne[0], t.ne[0]);
                local[ll].float_experts[p] = {upload(values.data(), values.size() * sizeof(float)),
                                              GGML_F32, int(values.size() / t.ne[0]), int(t.ne[0])};
                continue;
            }
            const WeightFormat *wf = nullptr;
            size_t st = 0, ax = 0;
            if (fp32 || !expert_proj_layout(t, wf, st, ax))
                throw std::runtime_error("deepseek41: unsupported routed weight layout for " + tname +
                                         " (GGML type " + std::to_string(t.type) +
                                         "; routed experts support IQ1_S, IQ2_XXS and X3, or F32 / MXFP4 for all three projections of a layer)");
            const int cols = int(t.ne[0]), rows = int(t.ne[1]);
            const auto wkey = std::make_tuple(wf, rows, cols);
            if (std::find(warmed.begin(), warmed.end(), wkey) == warmed.end()) {
                wf->warm_expert_bank(rows, cols);
                warmed.push_back(wkey);
            }
            const int mmq_id = wf->gemm_f32_id() >= 0 ? wf->gemm_f32_id() : wf->expert_kernel_id();
            if (mmq_id >= 0 && tqllm_cuda::mmq_supports(mmq_id, cols)) any_mmq = true;
            const int bpb = tqllm_cuda::tiled_block_bytes(wf->expert_kernel_id());
            if (bpb <= 0 || (rows % 16) != 0 || (cols % 128) != 0) all_banked_tileable = false;
            const MappedGguf *mapping = nullptr;
            std::function<std::vector<char>(uint64_t)> make_slice;
            if (t.make_slice) {
                make_slice = t.make_slice;
            } else {
                const auto &path = t.file.empty() ? g.path : t.file;
                auto &m = shard[path];
                if (!m) {
                    maps.push_back(std::make_unique<MappedGguf>(path));
                    m = maps.back().get();
                }
                mapping = m;
            }
            if (!wf->has_load_into() || (!mapping && !make_slice)) tier_ok = false;
            (*projs)[size_t(ll)][size_t(p)] = {mapping, std::move(make_slice), tname, t.type, wf, rows, cols, st, ax, bpb};
            slot_bytes[size_t(ll)] += st + ax;
        }
    }
    const size_t slot_total = std::accumulate(slot_bytes.begin(), slot_bytes.end(), size_t(0));
    if (!slot_total) return;
    // Warm MMQ runtime state before measuring free VRAM so its module allocations do not eat into keep_free.
    if (any_mmq) tqllm_cuda::mmq_warm();
    // Both first builds and rebuilds charge packed bytes only; leave their physical tails outside the slot plan.
    const size_t padding = std::count_if(slot_bytes.begin(), slot_bytes.end(), [](size_t b) { return b != 0; }) * kExpertBankMaxPadding;

    // Optional elastic pinned host expert tier on discrete PCIe GPUs (Flash-Next 512 MiB chunk model):
    // chunks attach lazily via fit_host_tier() after --fit settles (never during OOM retries), while we
    // reserve the estimated CUDA host-mapping page-table VRAM upfront in `padding` so --fit stays exact.
    if (slot_total < (size_t(1) << 20)) tier_ok = false;
    size_t max_slot_b = 0, total_all_experts_b = 0;
    double rank_tier_weight = 0.0;
    for (size_t sb : slot_bytes) {
        if (!sb) continue;
        max_slot_b = std::max(max_slot_b, sb);
        total_all_experts_b += sb * size_t(cfg.n_experts);
        rank_tier_weight += double(sb) * double(sb);
    }
    size_t model_all_experts_b = 0;
    double total_tier_weight = 0.0;
    for (int l = 0; l < cfg.n_layer; ++l) {
        const std::string prefix = "blk." + std::to_string(l) + ".";
        size_t lb = 0;
        for (int p = 0; p < 3; ++p) {
            const auto it = g.tensors.find(prefix + kGlmExpertProjection[p]);
            if (it == g.tensors.end()) { lb = 0; break; }
            const size_t b = bank_slot_bytes(it->second);
            if (!b) { lb = 0; break; }
            lb += b;
        }
        model_all_experts_b += lb * size_t(cfg.n_experts);
        total_tier_weight += double(lb) * double(lb);
    }
    int coherent = 0;
    {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess)
            coherent = 0;
    }
    // Check per-size-class blocks inside one elastic chunk so no active layer class is ever empty.
    std::vector<int> class_per_chunk(local.size(), 0);
    if (tier_ok) {
        std::map<size_t, size_t> class_counts;
        for (size_t sb : slot_bytes)
            if (sb) ++class_counts[sb];
        for (size_t ll = 0; ll < local.size(); ++ll) {
            if (!slot_bytes[ll]) continue;
            const int pc = host_tier_class_blocks(kDs41HostTierChunk, class_counts[slot_bytes[ll]], slot_total);
            if (pc <= 0) { tier_ok = false; break; }
            class_per_chunk[ll] = pc;
        }
    }
    const size_t free_pre = device_free_bytes();
    const bool likely_partial = free_pre < total_all_experts_b + keep_free + padding;
    const int local_ranks = std::max(1, tp ? tp->local_ranks() : 1);
    const int world_ranks = std::max(local_ranks, tp ? tp->world() : 1);
    host_tier_plan = Ds41HostTierPlan{};
    host_tier_min_blocks = size_t(std::max(cfg.n_experts_used * int(local.size()), 256));
    host_tier_total_experts_b = total_all_experts_b;
    if (!coherent && tier_ok && likely_partial && max_slot_b > 0) {
        const size_t min_bytes = host_tier_min_blocks * max_slot_b;
        const auto env = ds41_parse_host_tier_env(std::getenv("TQLLM_HOST_TIER"));
        host_tier_plan = ds41_plan_host_tier(
            initial_host_avail, host_ram_bytes(), total_all_experts_b, model_all_experts_b,
            local_ranks, world_ranks, min_bytes, env, is_wsl(), rank_tier_weight, total_tier_weight);
    }

    const size_t padding_with_tier = padding + host_tier_plan.vram_overhead;
    const size_t free = device_free_bytes();
    const size_t min_bank = slot_total * size_t(cfg.n_experts_used);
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
    const auto plan = expert_layer_slots(budget, slot_bytes, spread, cfg.n_experts_used, cfg.n_experts);
    expert_bytes = plan.bytes + padding_with_tier;
    host_tier_vram_bank_b = plan.bytes;
    layer_slot_bytes = std::move(slot_bytes);
    layer_planned_slots = plan.slots;
    res_slot_cache.resize(local.size());
    const int max_slots = *std::max_element(plan.slots.begin(), plan.slots.end());
    max_layer_slot_bytes = max_slot_b;
    bool any_partial = false;
    for (size_t ll = 0; ll < local.size(); ++ll)
        if (layer_slot_bytes[ll] && plan.slots[ll] < cfg.n_experts) any_partial = true;
    any_partial_experts = any_partial;
    const MixedExpertCache::Source source = [projs](int l, int expert) {
        std::array<ExpertPayload, 3> out{};
        for (int p = 0; p < 3; ++p) {
            const auto &src = (*projs)[size_t(l)][size_t(p)];
            if (src.make_slice) {
                auto buf = std::make_shared<std::vector<char>>(src.make_slice(uint64_t(expert)));
                out[size_t(p)] = {src.type, {buf->data(), buf->size()}, std::move(buf)};
            } else {
                out[size_t(p)] = {src.type, src.map->expert(src.name, uint64_t(expert)), {}};
            }
        }
        return out;
    };
    bank = std::make_unique<MixedExpertCache>(int(local.size()), cfg.n_experts, cfg.hidden, cfg.ff_exp, max_slots, budget, source, s());
    auto caps = plan.slots;
    for (int &cap : caps) cap = std::max(cap, 1);
    bank->set_layer_slots(caps);
    bank_miss_stream = bank->set_miss_stream(miss_stream.get());
    tiled_experts = all_banked_tileable;
    tiled_experts_guard.set(tiled_experts);
    bank->set_tiled_experts(tiled_experts);
    // Overlap CPU GGUF expert repacking with the PCIe copies of earlier misses on the miss stream.
    bank->set_loader_miss_pipeline(true);
    // lent banks come back with their hottest experts; the rest drip in while the ranks wait on each other or idle
    bank->set_loader_drip(true);
    bank->set_adaptive_heat(true);
    const size_t min_class_blocks = size_t(std::max(32, 4 * cfg.n_experts_used));
    const size_t total_blocks_per_chunk = tier_ok ? size_t(HostExpertTier::blocks_for(layer_slot_bytes, host_tier_plan.chunk_bytes)) : 0;
    host_tier_min_viable_chunks = tier_ok
        ? ds41_host_tier_min_chunks(host_tier_min_blocks, total_blocks_per_chunk, layer_slot_bytes, class_per_chunk, min_class_blocks)
        : std::numeric_limits<int>::max();
    if (any_partial && host_tier_plan.elastic_chunks >= host_tier_min_viable_chunks && host_tier_plan.elastic_chunks > 0) {
        const int readers = std::max(1, std::min(4, int(std::max(1u, std::thread::hardware_concurrency()) / (2 * size_t(local_ranks)))));
        auto load_fn = [projs, tiled = tiled_experts,
                        discard = host_tier_discard_pages](int l, int expert, char *dst) {
            size_t off = 0;
            std::vector<char> scratch, slice_buf;
            const bool drop_pages = discard && discard->load(std::memory_order_relaxed);
            for (int p = 0; p < 3; ++p) {
                const auto &pr = (*projs)[size_t(l)][size_t(p)];
                GgufBytes raw{};
                if (pr.make_slice) {
                    slice_buf = pr.make_slice(uint64_t(expert));
                    raw = {slice_buf.data(), slice_buf.size()};
                } else {
                    raw = pr.map->expert(pr.name, uint64_t(expert));
                }
                char *dst_p = dst + off;
                char *dst_aux = pr.aux_stride ? (dst_p + pr.stride) : nullptr;
                Mat m{};
                if (tiled && pr.tile_bpb > 0) {
                    if (scratch.size() < pr.stride) scratch.resize(pr.stride);
                    if (!pr.wf->load_into(raw.data, raw.size, pr.rows, pr.cols, scratch.data(), pr.stride, dst_aux, pr.aux_stride, m))
                        throw std::logic_error("deepseek41: host tier load_into refused " + pr.name);
                    tqllm_cuda::tile_expert_rows(scratch.data(), dst_p, pr.rows, pr.cols, pr.tile_bpb);
                } else {
                    if (!pr.wf->load_into(raw.data, raw.size, pr.rows, pr.cols, dst_p, pr.stride, dst_aux, pr.aux_stride, m))
                        throw std::logic_error("deepseek41: host tier load_into refused " + pr.name);
                }
                if (drop_pages && pr.map) (void) pr.map->discard_pages(raw);
                off += pr.stride + pr.aux_stride;
            }
        };
        layer_tier_per_chunk = std::move(class_per_chunk);
        host_tier = std::make_unique<HostExpertTier>(
            int(local.size()), cfg.n_experts, layer_slot_bytes,
            nullptr, 0, std::move(load_fn), readers,
            host_tier_plan.chunk_bytes, host_tier_plan.elastic_chunks);
    } else {
        host_tier_plan = Ds41HostTierPlan{};
    }
    drip_bw_bpus = host_tier ? 8000.0 : 2000.0;
    std::fprintf(stderr, "deepseek41: layers %d..%d, expert banks up to %d/%d slots (%.2f GiB planned)\n",
                 lo, hi - 1, max_slots, cfg.n_experts, double(plan.bytes) / (size_t(1) << 30));
}

int Ds41Cuda::host_tier_layer_max_miss(int local_layer) const {
    if (!host_tier_enabled_in_bank || !host_tier || size_t(local_layer) >= layer_tier_per_chunk.size() ||
        layer_tier_per_chunk[size_t(local_layer)] <= 0)
        return 0;
    const size_t cls_blocks = size_t(host_tier->attached_chunks()) * size_t(layer_tier_per_chunk[size_t(local_layer)]);
    return int(std::max<size_t>(size_t(cfg.n_experts_used), cls_blocks / (host_tier_copy_back ? 2u : 1u)));
}

void Ds41Cuda::fit_host_tier_for_request(size_t extra_host_need) {
    // Allow initial attach on first request; afterwards only detach under pressure on request paths
    // (re-attaching happens from drain_idle() to avoid synchronous cudaMallocHost spikes per request).
    fit_host_tier(extra_host_need, /*allow_reattach=*/!host_tier_fitted_once);
}

void Ds41Cuda::fit_host_tier(size_t extra_host_need, bool allow_reattach) {
    if (!host_tier || !bank || !host_tier->chunks() || host_tier_min_viable_chunks > host_tier->chunks()) return;
    const uint64_t chunk_b = uint64_t(host_tier->chunk_bytes());
    // Normal prefill scratch (< 512 MiB) is already covered by reserve_bytes; only charge large multi-GB host buffers.
    const uint64_t extra = extra_host_need > chunk_b ? uint64_t(extra_host_need) : 0;
    const uint64_t need = uint64_t(host_tier_plan.reserve_bytes) + extra;
    const uint64_t local_ranks = uint64_t(std::max(1, tp ? tp->local_ranks() : 1));
    auto avail_now = [] { return uint64_t(host_available_ram_bytes()); };
    const int before = host_tier->attached_chunks();
    const uint64_t cur_avail = avail_now();
    // Apply per-rank hysteresis on re-attach after initial fit so concurrent multi-rank fits
    // and small OS page-cache fluctuations never oscillate or thrash cudaMallocHost/cudaFreeHost.
    const bool first_fit = !host_tier_fitted_once;
    const uint64_t attach_margin = first_fit ? (2 * chunk_b) : (4 * local_ranks * chunk_b);
    const uint64_t fit_need = first_fit ? (need + 2 * chunk_b) : (need + attach_margin - chunk_b);
    const bool want_detach = before > 0 && cur_avail < need;
    const int target_add = (!want_detach && (first_fit || allow_reattach) && cur_avail >= need + attach_margin)
        ? ds41_host_tier_attach_chunks(before, host_tier->chunks(), host_tier_min_viable_chunks,
                                       cur_avail, fit_need, chunk_b)
        : 0;
    const bool want_attach = target_add > 0;
    host_tier_fitted_once = true;
    if (!want_detach && !want_attach) return;
    if (!drain_streams()) {
        unusable = true;
        if (tp) tp->shutdown();
        throw std::runtime_error("deepseek41: CUDA stream drain failed before fitting host expert tier");
    }
    if (host_tier_enabled_in_bank) {
        bank->set_host_tier(nullptr);
        host_tier_enabled_in_bank = false;
    }
    ds41_check(cudaDeviceSynchronize(), "draining CUDA before fitting host expert tier");
    host_tier->complete(host_tier->mark() + 1);
    int now = before;
    if (want_detach) {
        // Detach only: never re-attach in the same call so concurrent ranks freeing chunks cannot bounce and wipe cache.
        const uint64_t detach_target = need + 2 * chunk_b;
        for (int k = host_tier->chunks() - 1; k >= 0 && avail_now() < detach_target; --k)
            if (host_tier->attached(k)) (void) cudaFreeHost(host_tier->detach(k));
        now = host_tier->attached_chunks();
    } else {
        for (int k = 0; k < host_tier->chunks(); ++k) {
            if (host_tier->attached(k)) continue;
            if (avail_now() < fit_need + chunk_b) break;
            char *m = nullptr;
            if (cudaMallocHost(reinterpret_cast<void **>(&m), host_tier->chunk_bytes()) != cudaSuccess) {
                (void) cudaGetLastError();
                break;
            }
            host_tier->attach(k, m);
        }
        now = host_tier->attached_chunks();
    }
    const size_t min_class_blocks = size_t(std::max(32, 4 * cfg.n_experts_used));
    bool class_ok = now >= host_tier_min_viable_chunks && size_t(host_tier->blocks()) >= host_tier_min_blocks;
    for (size_t ll = 0; ll < layer_tier_per_chunk.size() && class_ok; ++ll) {
        if (!layer_slot_bytes[ll]) continue;
        if (size_t(now) * size_t(layer_tier_per_chunk[ll]) < min_class_blocks) class_ok = false;
    }
    if (!class_ok) {
        for (int k = host_tier->chunks() - 1; k >= 0; --k)
            if (host_tier->attached(k)) (void) cudaFreeHost(host_tier->detach(k));
        host_tier_enabled_in_bank = false;
        if (before > 0)
            std::fprintf(stderr, "deepseek41: layers %d..%d, pinned host expert tier detached under RAM pressure (%.1f GiB reserve)\n",
                         lo, hi - 1, double(need) / double(size_t(1) << 30));
        return;
    }
    const size_t attached_bytes = size_t(now) * host_tier->chunk_bytes();
    const bool cb = ds41_host_tier_needs_copy_back(attached_bytes, host_tier_total_experts_b, host_tier_vram_bank_b);
    host_tier_copy_back = cb;
    host_tier_discard_pages->store(cb, std::memory_order_relaxed);
    bank->set_host_tier(host_tier.get(), /*prefetch=*/false, /*copy_back=*/cb);
    host_tier_enabled_in_bank = true;
    if (now != before)
        std::fprintf(stderr, "deepseek41: layers %d..%d, pinned host expert tier %d/%d chunks (%d blocks, %.2f GiB%s, %.1f GiB reserve)\n",
                     lo, hi - 1, now, host_tier->chunks(), host_tier->blocks(),
                     double(attached_bytes) / double(size_t(1) << 30),
                     cb ? ", copy-back" : "", double(need) / double(size_t(1) << 30));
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
    }
}

Ds41WorkShape Ds41Cuda::work_shape() const {
    return {
        cfg.hidden, cfg.hc_mult, cfg.ff_exp, cfg.n_experts_used, cfg.n_experts,
        cfg.head_dim, cfg.n_heads, cfg.q_lora_rank, cfg.o_groups, cfg.o_lora_rank,
        cfg.indexer_heads, cfg.indexer_top_k, block_stride,
        bank ? bank->slots() : 0, chunk,
    };
}

size_t Ds41Cuda::work_bytes_for(int w, int cand_stride) const {
    Ds41WorkShape shape = work_shape();
    if (cand_stride >= 0) shape.block_stride = cand_stride;
    const size_t batch_cap = std::min<size_t>(size_t(kDs41BatchAssign), size_t(w) * size_t(cfg.n_experts_used));
    const size_t mq_x_b = (cfg.hidden % 128 == 0) ? tqllm_cuda::mmq_act_bytes(int(batch_cap), cfg.hidden) : 0;
    const size_t mq_a_b = (cfg.ff_exp % 128 == 0) ? tqllm_cuda::mmq_act_bytes(int(batch_cap), cfg.ff_exp) : 0;
    return ds41_prefill_work_bytes(shape, w, mq_x_b, mq_a_b);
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
        planned_bank_bytes[l] = layer_slot_bytes[l] * size_t(layer_planned_slots[l]);
        const int temp_slots = std::min(layer_planned_slots[l], temp_bank_slots());
        max_temp_bank = std::max(max_temp_bank, layer_slot_bytes[l] * size_t(temp_slots) + kExpertBankMaxPadding);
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
    const int max_win = ds41_prefill_window_limit(
        capacity, free_headroom, chunk, work_fn, cfg.n_experts, min_slots, tier_bytes, borrow_at_max, split_world);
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
    kv_memory = make_cuda_kv_memory(s());
    swa.init(*kv_memory, hi - lo, ring_rows, swa_row_bytes);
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
    mhc_split_rows = hc * (2 + hc);
    mhc_splits = std::clamp((sm_count * 2 + mhc_split_rows - 1) / std::max(1, mhc_split_rows), 4, 16);
    mhc_split_buf = alloc(size_t(mhc_split_rows) * size_t(mhc_splits));
    main_split_cap = size_t(std::max({cfg.n_experts, mhc_split_rows, cfg.indexer_heads, 64})) * 16u;
    main_split_buf = alloc(main_split_cap);
    x = alloc(size_t(chunk) * H); y = alloc(size_t(chunk) * H);
    qr = alloc(chunk * cfg.q_lora_rank); q = alloc(size_t(chunk) * heads * D); kv = alloc(chunk * D);
    attended = alloc(size_t(chunk) * heads * D); o_mid = alloc(chunk * cfg.o_groups * cfg.o_lora_rank);
    constexpr int kDs41MaxAttnSplits = 32;
    attn_split_cap = kDs41MaxAttnSplits;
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
                                          size_t(kDs41VerifyMax) * size_t(engram_width));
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
    pinned_experts = alloc_host<int>(size_t(kDs41VerifyMax) * size_t(cfg.n_experts_used));
    pinned_slots = alloc_host<int>(std::max<size_t>(1, local.size()) * size_t(cfg.n_experts_used));
    pinned_asg = alloc_host<int>(std::max<size_t>(1, local.size()) * size_t(cfg.n_experts_used));
    const size_t dmap_ints = 2u * size_t(kDs41VerifyMax) * size_t(cfg.n_experts_used) * size_t(kDs41VerifyDedupStride);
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
    for (const auto &w : local) {
        for (const Mat *m : {&w.attn.fn.mat, &w.ffn.fn.mat, &w.router.mat,
                            &w.qa.mat, &w.qb.mat, &w.kv.mat, &w.oa.mat, &w.ob.mat, &w.engram.mat,
                            &w.compressor.mat, &w.compressor_gate.mat, &w.ik.mat, &w.iq.mat, &w.iw.mat,
                            &w.shared_gate.mat, &w.shared_up.mat, &w.shared_down.mat})
            if (m->fmt) dequant = std::max(dequant, size_t(m->rows) * m->cols);
        for (const Mat &gm : w.oa.groups)
            if (gm.fmt) dequant = std::max(dequant, size_t(gm.rows) * gm.cols);
    }
    dequant_half = alloc<__half>(dequant);
    if (hi == cfg.n_layer) scores = alloc(size_t(kDs41VerifyMax) * size_t(cfg.vocab));
    else if (lo == 0) scores = alloc(cfg.vocab);
    next_token = alloc<int>(kDs41VerifyMax);
    next_tokens_host = alloc_host<int>(kDs41VerifyMax);
}

size_t Ds41Cuda::kv_device_bytes() const {
    size_t bytes = swa.pool->bytes(KvTier::device);
    for (const auto &cache : compressed)
        if (cache.pool) bytes += cache.pool->bytes(KvTier::device);
    if (dspark) bytes += dspark->kv_device_bytes();
    return bytes;
}

namespace {
struct Ds41CostBreakdown {
    std::vector<uint64_t> non_expert;
    std::vector<uint64_t> exp_slot;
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
    const uint64_t swa_rows = std::min<uint64_t>(context, uint64_t(cfg.sliding_window) + std::max(kDs41Chunk - 1, kDs41PrefixSlack));
    Ds41CostBreakdown out;
    out.non_expert.assign(cfg.n_layer, swa_row * swa_rows);
    out.exp_slot.assign(cfg.n_layer, 0);
    for (const auto &[name, tensor] : g.tensors) {
        if (name == "output.weight") {
            out.head_bytes = tensor.bytes;
            continue;
        }
        if (name.compare(0, 4, "blk.") != 0 || name.find("_vl.") != std::string::npos) continue;
        const int layer = std::stoi(name.substr(4));
        if (layer >= 0 && layer < cfg.n_layer) {
            const auto slot = name.find("_exps.weight") != std::string::npos ? bank_slot_bytes(tensor) : 0;
            if (slot) out.exp_slot[layer] += slot;
            else out.non_expert[layer] += tensor.bytes;
        }
    }
    for (int l = 0; l < cfg.n_layer; ++l)
        if (cfg.is_kv_source(l))
            out.non_expert[l] += uint64_t(context / cfg.compress_ratios[l]) * comp_row;
    return out;
}
}  // namespace

std::vector<uint64_t> ds41_split_costs(const GgufFile &g, const Ds41Config &cfg, uint32_t context,
                                       uint64_t total_free_budget, bool reference_quant) {
    auto bd = ds41_cost_breakdown(g, cfg, context, reference_quant);
    const uint64_t non_expert_bytes = std::accumulate(bd.non_expert.begin(), bd.non_expert.end(), uint64_t(0));
    const uint64_t slot_bytes_sum = std::accumulate(bd.exp_slot.begin(), bd.exp_slot.end(), uint64_t(0));
    const uint64_t bank_slots =
        ds41_estimate_split_slots(total_free_budget, non_expert_bytes, slot_bytes_sum, cfg.n_experts_used, cfg.n_experts);
    for (int l = 0; l < cfg.n_layer; ++l) bd.non_expert[l] += bd.exp_slot[l] * bank_slots;
    return bd.non_expert;
}

Ds41TargetVram ds41_target_vram_bytes(const GgufFile &g, const Ds41Config &cfg, uint32_t context, bool reference_quant) {
    const auto bd = ds41_cost_breakdown(g, cfg, context, reference_quant);
    Ds41TargetVram out;
    out.non_expert_bytes = std::accumulate(bd.non_expert.begin(), bd.non_expert.end(), uint64_t(0));
    out.head_bytes = bd.head_bytes;
    const uint64_t slot_bytes_sum = std::accumulate(bd.exp_slot.begin(), bd.exp_slot.end(), uint64_t(0));
    out.routed_expert_bytes = slot_bytes_sum * uint64_t(cfg.n_experts);
    return out;
}

std::unique_ptr<Engine> make_ds41_engine(const GgufFile &g, Ds41Config cfg, uint32_t context, LayerRange range,
                                        std::shared_ptr<TpComm> comm, size_t budget, bool quant,
                                        size_t keep_free, size_t *planned_experts, bool prompt_reuse,
                                        size_t host_avail, const std::string &draft_model, bool dspark_cpu_experts) {
    require_mma("DeepSeek-V4.1 (CUDA engine)");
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
                                             keep_free, prompt_reuse, host_avail, draft_model, dspark_cpu_experts);
    if (planned_experts) *planned_experts = engine->expert_bytes;
    return engine;
}

void ds41_fit_host_tier(Engine &engine) {
    auto *ds = dynamic_cast<Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_fit_host_tier called on non-ds41 engine");
    ds->fit_host_tier();
    if (!ds->host_tier_enabled_in_bank && ds->pf_window > kDs41PlanPrefillBaseMax)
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

void ds41_sync_dspark_conf(Engine &engine, bool cluster_any_partial) {
    auto *ds = dynamic_cast<Ds41Cuda *>(&engine);
    if (!ds) throw std::logic_error("deepseek41: ds41_sync_dspark_conf called on non-ds41 engine");
    ds->apply_dspark_conf(cluster_any_partial, /*log_threshold=*/true);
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
