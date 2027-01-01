#include "nemochonk_cuda_impl.hpp"
#include "nemochonk_kernels.cuh"

#include "dequant.hpp"
#include "device_caps.hpp"
#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "fitq_v2.hpp"
#include "formats/weight/nvfp4_mma_experts.cuh"
#include "host_tier_attach.hpp"
#include "os_file.hpp"
#include "quant_kernels.cuh"
#include "tp_comm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace tqllm {
namespace {

size_t elements(const GgufTensor & t) {
    return std::accumulate(t.ne.begin(), t.ne.end(), size_t(1), std::multiplies<>());
}

}  // namespace

bool nemochonk_can_dense_requant() {
    return has_bf16() && weight_format(1020u) != nullptr;
}

bool nemochonk_can_fp8_requant() {
    return has_bf16() && weight_format(GGML_MXFP8) != nullptr;
}

bool nemochonk_can_nvfp4_requant() {
    return has_bf16() && weight_format(1018u) != nullptr;
}

void nemochonk_require_dense_quant_caps(NemoChonkDenseQuant dq) {
    const bool has_q8e = nemochonk_can_dense_requant();
    const bool has_fp8 = nemochonk_can_fp8_requant();
    const bool has_nvfp4 = nemochonk_can_nvfp4_requant();
    if (!nemochonk_dense_quant_supported(dq, has_q8e, has_fp8, has_nvfp4)) {
        if (dq == NemoChonkDenseQuant::Q8_0) {
            throw std::invalid_argument(
                "NemoChonk: --dense-quant q8_0 requires Q8E dense requantization (use --dense-quant off)");
        }
        if (dq == NemoChonkDenseQuant::Fp8) {
            throw std::invalid_argument(
                has_q8e
                    ? "NemoChonk: --dense-quant fp8 requires MXFP8 dense requantization (use --dense-quant off or q8_0)"
                    : "NemoChonk: --dense-quant fp8 requires MXFP8 dense requantization (use --dense-quant off)");
        }
        throw std::invalid_argument(
            has_q8e
                ? "NemoChonk: --dense-quant nvfp4 requires NVF4 dense requantization (use --dense-quant off or q8_0)"
                : "NemoChonk: --dense-quant nvfp4 requires NVF4 dense requantization (use --dense-quant off)");
    }
}

void nemochonk_check(cudaError_t status, const char * what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("nemochonk: ") + what + ": " + cudaGetErrorString(status));
}

void NemoChonkEmbedReader::open(const GgufFile & g, const std::string & name) {
    const auto & t = g.tensors.at(name);
    if (t.ne.size() < 2) throw std::runtime_error("nemochonk: token_embd tensor must be 2D");
    hidden_ = size_t(t.ne[0]);
    vocab_ = size_t(t.ne[1]);
    type_ = t.type;
    tensor_bytes_ = size_t(t.bytes);
    if (t.gather) {
        gather_fn_ = t.gather;
    } else if (!t.built() && !gguf_is_fitq2(type_)) {
        uint64_t b_elems = 0, b_bytes = 0;
        if (!gguf_block_layout(type_, b_elems, b_bytes) || b_elems == 0 || (uint64_t(hidden_) % b_elems) != 0)
            throw std::runtime_error("nemochonk: unsupported token_embd type " + std::to_string(type_));
        const uint64_t expect_row = (uint64_t(hidden_) / b_elems) * b_bytes;
        if (vocab_ == 0 || t.bytes % vocab_ != 0 || (t.bytes / vocab_) != expect_row)
            throw std::runtime_error("nemochonk: token_embd payload size mismatch for " + name);
        path_ = t.file.empty() ? g.path : t.file;
        offset_ = t.offset;
        row_bytes_ = size_t(expect_row);
        try {
            map_ = MappedGguf::raw(path_);
            const GgufBytes vw = map_->view(t);
            if (vw.data && vw.size == size_t(t.bytes)) mapped_base_ = vw.data;
        } catch (...) {
            map_.reset();
            mapped_base_ = nullptr;
        }
        if (!mapped_base_) {
            file_ = std::make_shared<os::ReadFile>(path_);
            if (!file_->ok()) throw std::runtime_error("nemochonk: cannot open embedding file " + path_);
            file_->advise_random();
        }
    } else {
        fallback_f32_ = nemochonk_read_f32_tensor(g, name);
        tensor_bytes_ = fallback_f32_.size() * sizeof(float);
    }
}

void NemoChonkEmbedReader::gather_f32(const uint32_t * ids, size_t n, float * dst) const {
    if (vocab_ == 0) throw std::logic_error("nemochonk: embedding reader not opened");
    if (n == 0) return;
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] >= vocab_)
            throw std::out_of_range("nemochonk: embedding token ID " + std::to_string(ids[i]) + " out of range");
    }
    if (gather_fn_) {
        std::vector<uint64_t> u64(n);
        for (size_t i = 0; i < n; ++i) u64[i] = ids[i];
        gather_fn_(u64, dst);
        return;
    }
    if (!fallback_f32_.empty()) {
        for (size_t i = 0; i < n; ++i) {
            std::memcpy(dst + i * hidden_, fallback_f32_.data() + size_t(ids[i]) * hidden_, hidden_ * sizeof(float));
        }
        return;
    }
    if (mapped_base_) {
        for (size_t i = 0; i < n; ++i) {
            dequantize_host_rows(type_, mapped_base_ + size_t(ids[i]) * row_bytes_, row_bytes_,
                                 dst + i * hidden_, 1, int64_t(hidden_));
        }
        return;
    }
    if (!file_ || !file_->ok()) throw std::runtime_error("nemochonk: embedding file handle unavailable: " + path_);
    if (raw_buf_.size() != row_bytes_) raw_buf_.resize(row_bytes_);
    for (size_t i = 0; i < n; ++i) {
        const uint64_t pos = offset_ + uint64_t(ids[i]) * uint64_t(row_bytes_);
        const int64_t got = file_->read_at(raw_buf_.data(), row_bytes_, pos);
        if (got < 0 || size_t(got) != row_bytes_)
            throw std::runtime_error("nemochonk: short embedding read from " + path_);
        dequantize_host_rows(type_, raw_buf_.data(), row_bytes_, dst + i * hidden_, 1, int64_t(hidden_));
    }
}

void * NemoChonkCuda::allocate(size_t bytes) {
    if (!bytes) return nullptr;
    if (slab_alloc_active) {
        const size_t aligned = slab_cursor.align_up(bytes);
        if (aligned <= slab_cursor.max_sub_bytes() &&
            slab_cursor.cur_cap > 0 && slab_cursor.cur_offset <= slab_cursor.cur_cap &&
            aligned <= slab_cursor.cur_cap - slab_cursor.cur_offset) {
            const NemoChonkSlabStep step = slab_cursor.plan_alloc(bytes);
            return active_slab_base + step.offset;
        }
        const NemoChonkSlabStep step = slab_cursor.plan_alloc(bytes, require_vram_room(bytes, "NemoChonk weights and buffers"));
        if (!step.direct) {
            void * slab_ptr = nullptr;
            if (cudaMalloc(&slab_ptr, step.new_slab_bytes) == cudaSuccess) {
                NemoChonkAlloc slab_owner(slab_ptr);
                try {
                    memory.push_back(std::move(slab_owner));
                } catch (...) {
                    slab_cursor.close_slab();
                    active_slab_base = nullptr;
                    throw;
                }
                active_slab_base = static_cast<char *>(slab_ptr);
                return active_slab_base + step.offset;
            }
            (void)cudaGetLastError();
            slab_cursor.close_slab();
            active_slab_base = nullptr;
        }
        void * ptr = nullptr;
        nemochonk_check(cudaMalloc(&ptr, bytes), "allocating CUDA memory");
        NemoChonkAlloc owner(ptr);
        memory.push_back(std::move(owner));
        return ptr;
    }
    require_vram_room(bytes, "NemoChonk weights and buffers");
    void * ptr = nullptr;
    nemochonk_check(cudaMalloc(&ptr, bytes), "allocating CUDA memory");
    NemoChonkAlloc owner(ptr);
    memory.push_back(std::move(owner));
    return ptr;
}

void * NemoChonkCuda::allocate_host(size_t bytes) {
    if (!bytes) return nullptr;
    void * ptr = nullptr;
    nemochonk_check(cudaMallocHost(&ptr, bytes), "allocating pinned host memory");
    NemoChonkHostAlloc owner(ptr);
    host_memory.push_back(std::move(owner));
    return ptr;
}

const void * NemoChonkCuda::upload(const void * src, size_t bytes) {
    const auto t0 = std::chrono::steady_clock::now();
    void * ptr = allocate(bytes);
    if (bytes) {
        if (upload_stager.active()) {
            upload_stager.stage_copy(ptr, src, bytes);
        } else {
            nemochonk_check(cudaMemcpyAsync(ptr, src, bytes, cudaMemcpyHostToDevice, s()), "uploading weights");
            nemochonk_check(cudaStreamSynchronize(s()), "waiting for weight upload");
        }
    }
    upload_accum_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return ptr;
}

void NemoChonkCuda::synchronize_blocking(const char * what) {
    nemochonk_check(cudaGetLastError(), what);
    if (sync_ev) {
        nemochonk_check(cudaEventRecord(sync_ev.get(), s()), what);
        nemochonk_check(cudaEventSynchronize(sync_ev.get()), what);
    } else {
        nemochonk_check(cudaStreamSynchronize(s()), what);
    }
    cpu_out_up.settle();
    mtp_embed_up.settle();
    graph_pos_up.settle();
    gdp_rollback_pending = false;
    check_expert_slots();
}

static int resolve_and_log_chunk(uint32_t ctx, int chunk_override, int hidden, int top_k) {
    const int def_chunk = nemochonk_default_chunk(hidden);
    bool chunk_clamped = false;
    const int eff_chunk = nemochonk_resolve_chunk(chunk_override, def_chunk, top_k, &chunk_clamped);
    const int final_chunk = int(std::min<uint32_t>(ctx, uint32_t(eff_chunk)));
    if (chunk_clamped && ctx > 0) {
        if (chunk_override > 0) {
            if (final_chunk < eff_chunk) {
                std::fprintf(stderr,
                             "nemochonk: --nemochonk-chunk %d clamped to %d (gather rows = chunk x top-k %d must stay <= %d), capped at ctx -> %d\n",
                             chunk_override, eff_chunk, std::max(1, top_k), kNemoChonkGatherGridMaxY, final_chunk);
            } else {
                std::fprintf(stderr,
                             "nemochonk: --nemochonk-chunk %d clamped to %d (gather rows = chunk x top-k %d must stay <= %d)\n",
                             chunk_override, eff_chunk, std::max(1, top_k), kNemoChonkGatherGridMaxY);
            }
        } else {
            if (final_chunk < eff_chunk) {
                std::fprintf(stderr,
                             "nemochonk: default prefill chunk %d clamped to %d (gather rows = chunk x top-k %d must stay <= %d), capped at ctx -> %d\n",
                             def_chunk, eff_chunk, std::max(1, top_k), kNemoChonkGatherGridMaxY, final_chunk);
            } else {
                std::fprintf(stderr,
                             "nemochonk: default prefill chunk %d clamped to %d (gather rows = chunk x top-k %d must stay <= %d)\n",
                             def_chunk, eff_chunk, std::max(1, top_k), kNemoChonkGatherGridMaxY);
            }
        }
    }
    return final_chunk;
}

NemoChonkCuda::NemoChonkCuda(const GgufFile & g, NemoChonkConfig config, uint32_t ctx, LayerRange range,
                             std::shared_ptr<TpComm> comm, size_t expert_budget, size_t keep_free,
                             size_t * planned_experts, size_t shared_host_avail, bool enable_mtp,
                             bool prompt_cache, int prefill_int8,
                             NemoChonkDenseQuant dense_quant,
                             SplitFitHint * fit_hint,
                             int chunk_override, int super_max_override,
                             std::optional<size_t> host_tier_rank_budget)
    : cfg(std::move(config)), capacity(ctx), lo(int(range.lo)), hi(int(range.hi)),
      tp(std::move(comm)),
      chunk(resolve_and_log_chunk(ctx, chunk_override, cfg.hidden, cfg.n_expert_used)),
      pf_chunk(chunk),
      super_max_win(nemochonk_resolve_super_max(super_max_override, kNemoChonkSuperMaxPartialRam)),
      mtp_enabled(enable_mtp), prompt_cache_on(prompt_cache),
      prefill_int8_opt(prefill_int8), dense_quant_mode(dense_quant),
      copy_idx(SuffixCopyOptions{4, enable_mtp ? 20 : 4, 64, 64}) {
    if (ctx == 0 || ctx > uint32_t(std::numeric_limits<int>::max() / 2))
        throw std::invalid_argument("nemochonk: invalid context length " + std::to_string(ctx));
    if (lo < 0 || hi > cfg.n_layer || lo >= hi)
        throw std::invalid_argument("nemochonk: invalid layer range");
    if (mtp_enabled && !cfg.has_mtp)
        throw std::invalid_argument("nemochonk: --mtp requested but checkpoint has no MTP head");
    require_bf16("NemoChonk");
    nemochonk_require_dense_quant_caps(dense_quant_mode);
    if (cudaGetDevice(&owner_dev) != cudaSuccess) {
        (void)cudaGetLastError();
        owner_dev = 0;
    }
    nemochonk_validate_schema(g, cfg);
    eos_id = nemochonk_eos_id(g, cfg);
    if (const auto it = g.kv.find("tokenizer.ggml.tokens"); it != g.kv.end()) {
        const auto & toks = it->second.strs;
        const size_t scan_lim = std::min<size_t>(toks.size(), 1024u);
        for (size_t i = 0; i < scan_lim && (tok_inst == ~0u || tok_inst_end == ~0u); ++i) {
            if (toks[i] == "[INST]") tok_inst = uint32_t(i);
            else if (toks[i] == "[/INST]") tok_inst_end = uint32_t(i);
        }
        if (tok_inst == ~0u || tok_inst_end == ~0u) {
            for (size_t i = scan_lim; i < toks.size() && (tok_inst == ~0u || tok_inst_end == ~0u); ++i) {
                if (toks[i] == "[INST]") tok_inst = uint32_t(i);
                else if (toks[i] == "[/INST]") tok_inst_end = uint32_t(i);
            }
        }
    }
    const auto t_ctor0 = std::chrono::steady_clock::now();
    const auto t_setup0 = t_ctor0;
    const size_t host_avail = shared_host_avail ? shared_host_avail : host_available_ram_bytes();

    cudaStream_t st = nullptr;
    nemochonk_check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "creating CUDA stream");
    stream.reset(st);
    cudaStream_t ms = nullptr;
    nemochonk_check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking), "creating miss CUDA stream");
    miss_stream.reset(ms);
    cudaStream_t ds = nullptr;
    nemochonk_check(cudaStreamCreateWithFlags(&ds, cudaStreamNonBlocking), "creating D2H CUDA stream");
    d2h_stream.reset(ds);
    cudaEvent_t ev = nullptr;
    nemochonk_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "creating router CUDA event");
    route_ev.reset(ev);
    cudaEvent_t xev = nullptr;
    nemochonk_check(cudaEventCreateWithFlags(&xev, cudaEventDisableTiming), "creating CPU latent CUDA event");
    cpu_x_ev.reset(xev);
    cudaEvent_t sev = nullptr;
    nemochonk_check(cudaEventCreateWithFlags(&sev, cudaEventBlockingSync | cudaEventDisableTiming),
                    "creating blocking sync CUDA event");
    sync_ev.reset(sev);

    cublasHandle_t new_blas = nullptr;
    const cublasStatus_t blas_st = cublasCreate(&new_blas);
    if (blas_st != CUBLAS_STATUS_SUCCESS) {
        if (blas_st == CUBLAS_STATUS_ALLOC_FAILED)
            throw std::runtime_error("nemochonk: out of memory creating cuBLAS handle");
        throw std::runtime_error("nemochonk: creating cuBLAS handle failed (status " + std::to_string(blas_st) + ")");
    }
    blas.reset(new_blas);
    if (cublasSetStream(blas.get(), s()) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("nemochonk: binding cuBLAS stream failed");
    const double init_ctx_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_setup0).count();

    load_weights(g);

    const auto t_state0 = std::chrono::steady_clock::now();
    bank_keep_free = std::max(keep_free, kNemoChonkMinDecodeReserve);
    allocate_state();
    const size_t planned_exp = setup_experts(g, expert_budget, bank_keep_free, host_avail, fit_hint,
                                             host_tier_rank_budget);
    if (planned_experts) *planned_experts = planned_exp;
    synchronize();
    load_timings.graph_setup_ms = init_ctx_ms +
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_state0).count();
    load_timings.total_load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ctor0).count();
    load_timings.populated = true;
}

NemoChonkCuda::~NemoChonkCuda() {
    const NemoChonkScopedDevice dev_guard(owner_dev);
    drain_streams();
    clear_decode_graphs(true);
    mm_img_host.clear();
    dsa_idx_scores_mem.reset();
    gumbel_sampler.reset();
    cpu_exec.reset();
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
        (void)cudaDeviceSynchronize();
        host_tier_release_all_noexcept(*host_tier, host_tier_chunks);
    }
    // Destroy all CUDA resources while owner_dev is still active (member dtors run after dev_guard unwinds).
    sw_cache.release();
    pinned_logits.reset();
    bank_owner.reset();
    bank.reset();
    host_tier.reset();
    pc_snap = PrefixSnap{};
    pc_sys = PrefixSnap{};
    pc_anchor = PrefixSnap{};
    dsa_kv.reset();
    dsa_ik_kv.reset();
    kv_memory.reset();
    i8_gemm.reset();
    fp8_gemm.reset();
    blas.reset();
    for (auto & f : x3_dedup_up) f = CopyFence{};
    for (auto & f : lot_slots_up) f = CopyFence{};
    mtp_embed_up = CopyFence{};
    cpu_out_up = CopyFence{};
    graph_pos_up = CopyFence{};
    sync_ev.reset();
    cpu_x_ev.reset();
    route_ev.reset();
    d2h_stream.reset();
    miss_stream.reset();
    stream.reset();
    memory.clear();
    host_memory.clear();
}

void NemoChonkCuda::load_weights(const GgufFile & g) {
    const auto t_lw0 = std::chrono::steady_clock::now();
    slab_alloc_active = true;
    slab_cursor.close_slab();
    active_slab_base = nullptr;
    upload_accum_ms = 0.0;
    (void)upload_stager.init(s(), size_t(64) << 20, 256);

    struct StagerScopeGuard {
        NemoChonkPinnedDoubleBuffer & st;
        ~StagerScopeGuard() noexcept { st.release(); }
    } stager_guard{upload_stager};

    double read_accum_ms = 0.0;
    std::map<std::string, std::unique_ptr<os::ReadFile>> shard_readers;
    std::map<std::string, std::pair<uint64_t, uint64_t>> shard_ranges;

    auto read_tensor_into = [&](const GgufTensor & t, std::vector<char> & buf) {
        const auto tr0 = std::chrono::steady_clock::now();
        if (t.make || !t.parts.empty() || !t.header.empty()) {
            buf = g.read(t);
            if (t.release) t.release();
        } else {
            const std::string & path = t.file.empty() ? g.path : t.file;
            auto & rf = shard_readers[path];
            if (!rf) {
                rf = std::make_unique<os::ReadFile>(path);
                if (!rf->ok()) throw std::runtime_error("nemochonk: cannot open GGUF file " + path);
            }
            buf.resize(size_t(t.bytes));
            if (t.bytes > 0) {
                const int64_t got = rf->read_at(buf.data(), size_t(t.bytes), t.offset);
                if (got < 0 || uint64_t(got) != t.bytes) {
                    throw std::runtime_error("nemochonk: short GGUF tensor read from " + path);
                }
                auto it = shard_ranges.find(path);
                if (it == shard_ranges.end()) {
                    shard_ranges.emplace(path, std::make_pair(t.offset, t.offset + t.bytes));
                } else {
                    it->second.first = std::min(it->second.first, t.offset);
                    it->second.second = std::max(it->second.second, t.offset + t.bytes);
                }
                if (t.bytes >= (uint64_t(4) << 20)) {
                    const uint64_t page = uint64_t(os::page_size());
                    const uint64_t p0 = ((t.offset + page - 1u) / page) * page;
                    const uint64_t p1 = ((t.offset + t.bytes) / page) * page;
                    if (p1 > p0) (void)rf->drop_cache(p0, p1 - p0);
                }
            }
        }
        read_accum_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
    };

    std::vector<char> vec_raw_scratch;
    auto read_f32_fast = [&](const std::string & name) -> std::vector<float> {
        const auto & t = g.tensors.at(name);
        const size_t ne = elements(t);
        read_tensor_into(t, vec_raw_scratch);
        std::vector<float> out(ne);
        if (t.ne.size() >= 2 && t.ne[0] > 0) {
            const int64_t cols = int64_t(t.ne[0]);
            const int64_t rows = int64_t(ne / size_t(cols));
            dequantize_host_rows(t.type, vec_raw_scratch.data(), vec_raw_scratch.size(), out.data(), rows, cols);
        } else {
            dequantize_host(t.type, vec_raw_scratch.data(), out.data(), int64_t(ne));
        }
        return out;
    };
    auto timed_cfg_vec = [&](auto && fn) -> std::vector<float> {
        const auto tr0 = std::chrono::steady_clock::now();
        auto v = fn();
        read_accum_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        return v;
    };

    const Upload put = [this](const void * data, size_t bytes) { return upload(data, bytes); };
    const auto alloc_dev = [this](size_t bytes) { return allocate(bytes); };
    size_t max_dq = 0;
    const bool use_i8_dense = nemochonk_use_prefill_int8(
        prefill_int8_opt, tqllm_cuda::Int8Gemm::supported(), tqllm_cuda::Int8Gemm::default_on());
    const bool use_fp8_dense = tqllm_cuda::Fp8Gemm::mxfp8_supported();

    auto load_f32_vec = [&](const std::vector<float> & v) -> const float * {
        return static_cast<const float *>(upload(v.data(), v.size() * sizeof(float)));
    };
    auto load_named_vec = [&](const std::string & name) -> const float * {
        return load_f32_vec(read_f32_fast(name));
    };
    auto load_role_vec = [&](int blk, NemoChonkRole role) -> const float * {
        return load_named_vec(nemochonk_tensor_name(cfg, blk, role));
    };
    std::vector<char> role_raw_scratch;
    auto read_named_raw_into = [&](const std::string & name, bool reorder_hh, int hh_block,
                                   int & rows, int & cols, uint32_t & type, std::vector<char> & raw) {
        const auto & t = g.tensors.at(name);
        read_tensor_into(t, raw);
        cols = int(t.ne[0]);
        rows = int(elements(t) / size_t(cols));
        type = t.type;
        if (reorder_hh && cfg.dialect == NemoChonkDialect::Maya) {
            if (raw.size() % size_t(rows) != 0)
                throw std::runtime_error("nemochonk: non-uniform row stride during Householder reorder on " + name);
            raw = nemochonk_reorder_householder_bytes(raw, raw.size() / size_t(rows),
                                                      cfg.gdp_n_head, cfg.gdp_r, hh_block);
        }
    };
    int mempool_ok = 0;
    if (cudaDeviceGetAttribute(&mempool_ok, cudaDevAttrMemoryPoolsSupported, owner_dev) != cudaSuccess) {
        (void)cudaGetLastError();
        mempool_ok = 0;
    }
    auto trim_default_mempool = [&]() noexcept {
        if (!mempool_ok) return;
        if (trim_device_pool(owner_dev) != cudaSuccess) (void)cudaGetLastError();
    };
    auto upload_mat = [&](const std::vector<char> & raw, uint32_t type, int rows, int cols,
                          const std::string & name, bool is_lm_head, bool is_sensitive = false) -> Mat {
        if (type == GGML_F32) {
            return {upload(raw.data(), raw.size()), GGML_F32, rows, cols, nullptr, nullptr};
        }
        Mat m{};
        if (nemochonk_should_quantize_dense_mat(type, rows, cols, dense_quant_mode, is_sensitive)) {
            const int dst_fmt = (dense_quant_mode == NemoChonkDenseQuant::Q8_0) ? 0
                              : (dense_quant_mode == NemoChonkDenseQuant::Fp8)  ? 1
                                                                                : 2;
            m = load_dense_requant(raw.data(), type, rows, cols, dst_fmt, alloc_dev, s());
            ++dense_requant_count;
            dense_requant_src_bytes += raw.size();
            dense_requant_dst_bytes += nemochonk_dense_quant_bytes(rows, cols, dense_quant_mode);
            type = m.type;
        } else {
            const WeightFormat * fmt = weight_format(type);
            if (!fmt) throw std::runtime_error("nemochonk: unsupported CUDA weight format for " + name);
            // Load Q8_0 dense / LM-head matrices as compact Q8E (34 B/32 weights vs I8H 36 B/32) when cols % 64 == 0.
            if (type == GGML_Q8_0 && (cols % 64) == 0 && fmt->expert_format()) {
                fmt = fmt->expert_format();
            }
            m = fmt->load(raw, rows, cols, put, s());
        }
        if (!m.fmt || m.fmt->basis() != Basis::Plain)
            throw std::runtime_error("nemochonk: unsupported CUDA weight basis for " + name);
        // Rewrite eligible resident dense / LM-head matrices into 16x4 tiles (K6T/K5T/Q8ET/I8HT/NVF4T...) for +15-20% decode BW.
        // Gate on CUDA memory-pool support + staging headroom and trim immediately (including on throw) so
        // cudaFreeAsync's cached slab never shrinks device_free_bytes() for later matrices, --fit retries, or setup_experts().
        const int bpb = tqllm_cuda::dense_tiled_block_bytes(m.fmt->u4h_id());
        if (mempool_ok && bpb > 0 && (m.rows % 16) == 0 && (m.cols % 128) == 0 && tqllm::has_mma_m16n8()) {
            const size_t tmp_need = size_t(m.rows) * size_t(m.cols / 32) * size_t(bpb);
            if (device_free_bytes() > tmp_need + (size_t(128) << 20)) {
                struct PoolTrimGuard {
                    decltype(trim_default_mempool) & fn;
                    ~PoolTrimGuard() noexcept { fn(); }
                } trim_guard{trim_default_mempool};
                (void)tile_dense(m, s());
            }
        }
        if (type == GGML_BF16) any_bf16_dense = true;
        if (m.fmt->has_a8()) {
            const int max_n = is_lm_head ? kNemoChonkVerifyMax : chunk;
            a8_dense_ws_bytes = std::max(a8_dense_ws_bytes, m.fmt->a8_workspace_bytes(m, max_n, false));
            return m;
        }
        if (!is_lm_head && type != GGML_BF16 && type != GGML_F16) {
            if (m.type == GGML_MXFP8 && use_fp8_dense && (rows % 16) == 0 && (cols % 32) == 0) {
                fp8_max_w = std::max(fp8_max_w, size_t(rows) * size_t(cols));
                fp8_max_rows = std::max(fp8_max_rows, rows);
                return m;
            }
            if (m.type == 1018u) any_nvfp4_dense = true;
            bool dt = false;
            const int uid = m.fmt->u4h_id();
            const int pid = m.fmt->pair_matvec_id(dt);
            const bool can_gemm = m.fmt->has_gemm() && (cols % 64) == 0 &&
                                  ((uid >= 0 && uid != 3) || (dt && pid >= 0));
            const int dq_align = m.fmt->dequant_rows_h_align();
            const bool can_slab = dq_align > 0 && (rows % dq_align) == 0;
            const auto i8_path = nemochonk_dense_i8_path(rows, cols, dq_align, m.fmt->has_dequant_i8());
            const bool i8_eligible = (i8_path != NemoChonkDenseI8Path::None);
            if (i8_eligible) any_i8_eligible_dense = true;
            const bool use_i8 = i8_eligible && use_i8_dense;
            if (use_i8) {
                const int min_slab = std::max(dq_align, 16);
                i8_max_w = std::max({i8_max_w, size_t(rows) * size_t(cols),
                                     size_t(min_slab) * size_t(cols) * sizeof(__half)});
                i8_max_rows = std::max(i8_max_rows, rows);
                if (i8_path == NemoChonkDenseI8Path::Slab) need_i8_dq_slab = true;
            }
            if (!use_i8 || !can_slab) {
                max_dq = std::max(max_dq, size_t(rows) * size_t(cols));
                if (!can_gemm) need_perm_dequant = true;
            }
        }
        return m;
    };
    auto load_named_mat = [&](const std::string & name, bool reorder_hh = false, int hh_block = 0,
                              bool is_lm_head = false, std::vector<char> * keep_raw = nullptr,
                              bool is_sensitive = false, std::vector<char> * a8_key_out = nullptr) -> Mat {
        int rows = 0, cols = 0;
        uint32_t type = 0;
        std::vector<char> & dst_buf = keep_raw ? *keep_raw : role_raw_scratch;
        read_named_raw_into(name, reorder_hh, hh_block, rows, cols, type, dst_buf);
        Mat m = upload_mat(dst_buf, type, rows, cols, name, is_lm_head, is_sensitive);
        if (a8_key_out) *a8_key_out = (m.fmt && m.fmt->has_a8()) ? m.fmt->a8_input_key(dst_buf.data(), dst_buf.size()) : std::vector<char>{};
        return m;
    };
    auto load_role_mat = [&](int blk, NemoChonkRole role, bool reorder_hh = false, int hh_block = 0,
                             bool is_lm_head = false, std::vector<char> * keep_raw = nullptr,
                             std::vector<char> * a8_key_out = nullptr) -> Mat {
        return load_named_mat(nemochonk_tensor_name(cfg, blk, role), reorder_hh, hh_block, is_lm_head,
                              keep_raw, nemochonk_role_is_dense_quant_sensitive(role), a8_key_out);
    };
    auto a8_share_mask = [](const std::vector<std::vector<char>> & keys) -> uint8_t {
        uint8_t best = 0u;
        int best_cnt = 1;
        const size_t n = std::min<size_t>(keys.size(), 8u);
        for (size_t i = 0; i < n; ++i) {
            if (keys[i].empty()) continue;
            uint8_t mask = uint8_t(1u << i);
            int cnt = 1;
            for (size_t j = i + 1; j < n; ++j)
                if (keys[j] == keys[i]) { mask |= uint8_t(1u << j); ++cnt; }
            if (cnt > best_cnt) { best_cnt = cnt; best = mask; }
        }
        return best;
    };
    auto note_shared_a8 = [&](const Mat & m) {
        if (m.fmt && m.fmt->has_a8())
            a8_shared_act_bytes = std::max(a8_shared_act_bytes, m.fmt->a8_act_bytes(m.cols, chunk));
    };

    const int quant_fuse_max_rows = std::max({cfg.ff_dense_default, cfg.n_head * cfg.head_dim, cfg.shared_ff(), cfg.max_ff_exp()});
    bool rank_has_moe = (hi == cfg.n_layer && mtp_enabled);
    for (int blk = lo; blk < hi && !rank_has_moe; ++blk) {
        if (cfg.layers[size_t(blk)].has_moe) rank_has_moe = true;
    }
    // FITQ 2.0 never allocates dequant_half, so fused dense projections add 0 VRAM while staying within layer_scratch_b.
    const int64_t moe_scratch_f32_rows = rank_has_moe
        ? (int64_t(std::max(1, cfg.n_expert_used)) * int64_t(std::max(1, cfg.max_ff_exp()))) / 2
        : 0;
    const int fitq2_fuse_max_rows = std::max(
        quant_fuse_max_rows,
        int(std::min<int64_t>(moe_scratch_f32_rows, int64_t(std::numeric_limits<int>::max()))));
    constexpr size_t kX3MaxFusedParts = 4u;
    auto can_fuse_type = [](uint32_t ty, int cols) {
        if (ty == GGML_BF16 || ty == GGML_F16 || ty == GGML_F32) return true;
        if (ty == GGML_Q8_0) return (cols % 32) == 0;
        if (ty == GGML_IQ4_NL) return (cols % 128) == 0;
        if (ty == GGML_Q6_K) return (cols % 256) == 0;
        if (ty == GGML_X3) return (cols % 128) == 0;
        if (ty == GGML_NVFP4G) return (cols % 128) == 0;
        if (gguf_is_fitq2(ty) && ty != GGML_FITQ2_EXPS) return (cols % 128) == 0;
        return false;
    };
    struct FusedPart {
        NemoChonkRole role;
        bool reorder_hh = false;
        int hh_block = 0;
    };
    std::vector<char> fused_scratch;
    auto try_load_fused_named = [&](std::initializer_list<FusedPart> parts, const auto & resolve_name,
                                    const char * label, std::vector<char> * out_first_part = nullptr) -> Mat {
        uint32_t common_type = 0;
        int common_cols = 0, total_rows = 0;
        size_t total_bytes = 0;
        bool first = true;
        bool has_sensitive = false, all_sensitive = true;
        for (const auto & p : parts) {
            if (nemochonk_role_is_dense_quant_sensitive(p.role)) has_sensitive = true;
            else all_sensitive = false;
            const auto & t = g.tensors.at(resolve_name(p.role));
            const int cols = int(t.ne[0]);
            if (!can_fuse_type(t.type, cols)) return {};
            const int rows = int(elements(t) / size_t(cols));
            if (t.type == GGML_X3 && (rows % 128) != 0) return {};
            if (gguf_is_fitq2(t.type)) {
                if ((rows % 128) != 0) return {};
                if (p.reorder_hh && cfg.dialect == NemoChonkDialect::Maya) return {};
            }
            if (first) { common_type = t.type; common_cols = cols; first = false; }
            else if (t.type != common_type || cols != common_cols) return {};
            total_rows += rows;
            total_bytes += size_t(t.bytes);
        }
        const bool is_fitq2 = gguf_is_fitq2(common_type);
        const bool will_quant = (dense_quant_mode != NemoChonkDenseQuant::Off) &&
                                (common_type == GGML_BF16 || common_type == GGML_F16) && !all_sensitive;
        // A group that keeps its float weights as a whole is fused as without dense_quant (one GEMM shape, same rounding).
        if (will_quant && has_sensitive) return {};
        if (common_type == GGML_X3 && parts.size() > kX3MaxFusedParts) return {};
        // Keep quantized fused projections within the unfused dense row bound so dequant_half / layer_scratch never grows.
        const bool is_quant = (common_type != GGML_BF16 && common_type != GGML_F16 && common_type != GGML_F32);
        const int max_fuse_rows = is_fitq2 ? fitq2_fuse_max_rows : quant_fuse_max_rows;
        if ((is_quant || will_quant) && total_rows > max_fuse_rows) return {};
        if (is_fitq2) {
            std::vector<std::vector<char>> fitq2_parts;
            fitq2_parts.reserve(parts.size());
            std::vector<std::span<const char>> spans;
            spans.reserve(parts.size());
            for (const auto & p : parts) {
                int rows = 0, cols = 0;
                uint32_t type = 0;
                auto & buf = fitq2_parts.emplace_back();
                read_named_raw_into(resolve_name(p.role), p.reorder_hh, p.hh_block, rows, cols, type, buf);
                spans.emplace_back(buf.data(), buf.size());
            }
            if (!fitq::try_concat_fitq2_dense_payloads(spans, fused_scratch)) return {};
            if (out_first_part) *out_first_part = std::move(fitq2_parts[0]);
            return upload_mat(fused_scratch, common_type, total_rows, common_cols, label, /*is_lm_head=*/false, all_sensitive);
        }
        fused_scratch.clear();
        if (fused_scratch.capacity() < total_bytes) fused_scratch.reserve(total_bytes);
        bool saved_first = false;
        for (const auto & p : parts) {
            int rows = 0, cols = 0;
            uint32_t type = 0;
            read_named_raw_into(resolve_name(p.role), p.reorder_hh, p.hh_block, rows, cols, type, role_raw_scratch);
            if (out_first_part && !saved_first) {
                *out_first_part = role_raw_scratch;
                saved_first = true;
            }
            fused_scratch.insert(fused_scratch.end(), role_raw_scratch.begin(), role_raw_scratch.end());
        }
        if (fused_scratch.size() != total_bytes)
            throw std::runtime_error(std::string("nemochonk: ") + label + " weight payload size mismatch");
        return upload_mat(fused_scratch, common_type, total_rows, common_cols, label, /*is_lm_head=*/false, all_sensitive);
    };
    auto try_load_fused = [&](int blk, std::initializer_list<FusedPart> parts) -> Mat {
        return try_load_fused_named(parts, [&](NemoChonkRole r) { return nemochonk_tensor_name(cfg, blk, r); }, "fused");
    };
    auto load_dsa_weights = [&](NemoChonkLayer & lw, const auto & resolve_name, const char * label) {
        lw.dsa_fused = try_load_fused_named({
            {NemoChonkRole::AttnQ}, {NemoChonkRole::AttnK}, {NemoChonkRole::AttnV},
            {NemoChonkRole::IdxAttnK}, {NemoChonkRole::IdxProj},
        }, resolve_name, label);
        if (!lw.dsa_fused.p) {
            lw.dsa_qkv_fused = try_load_fused_named({
                {NemoChonkRole::AttnQ}, {NemoChonkRole::AttnK}, {NemoChonkRole::AttnV},
            }, resolve_name, label);
            lw.dsa_idx_fused = try_load_fused_named({
                {NemoChonkRole::IdxAttnK}, {NemoChonkRole::IdxProj},
            }, resolve_name, label);
            std::vector<std::vector<char>> dsa_keys(5);
            if (!lw.dsa_qkv_fused.p) {
                lw.wq = load_named_mat(resolve_name(NemoChonkRole::AttnQ), false, 0, false, nullptr, false, &dsa_keys[0]);
                lw.wk = load_named_mat(resolve_name(NemoChonkRole::AttnK), false, 0, false, nullptr, false, &dsa_keys[1]);
                lw.wv = load_named_mat(resolve_name(NemoChonkRole::AttnV), false, 0, false, nullptr, false, &dsa_keys[2]);
            }
            if (!lw.dsa_idx_fused.p) {
                lw.idx_wk = load_named_mat(resolve_name(NemoChonkRole::IdxAttnK), false, 0, false, nullptr, true, &dsa_keys[3]);
                lw.idx_proj = load_named_mat(resolve_name(NemoChonkRole::IdxProj), false, 0, false, nullptr, true, &dsa_keys[4]);
            }
            lw.mixer_a8_share = a8_share_mask(dsa_keys);
            if (lw.mixer_a8_share) {
                const Mat * const ms[5] = {&lw.wq, &lw.wk, &lw.wv, &lw.idx_wk, &lw.idx_proj};
                for (int i = 0; i < 5; ++i)
                    if (lw.mixer_a8_share & (1u << i)) { note_shared_a8(*ms[i]); break; }
            }
        }
        lw.wo = load_named_mat(resolve_name(NemoChonkRole::AttnOut));
        lw.idx_q_norm_w = load_named_vec(resolve_name(NemoChonkRole::IdxQNormW));
        lw.idx_q_norm_b = load_named_vec(resolve_name(NemoChonkRole::IdxQNormB));
        lw.idx_k_norm_w = load_named_vec(resolve_name(NemoChonkRole::IdxKNormW));
        lw.idx_k_norm_b = load_named_vec(resolve_name(NemoChonkRole::IdxKNormB));
        lw.idx_wqb = load_named_mat(resolve_name(NemoChonkRole::IdxAttnQB));
    };
    auto load_moe_weights = [&](NemoChonkLayer & lw, const auto & resolve_name, const char * label,
                                bool optional_pre_exp_norm, std::vector<char> * gate_raw_out,
                                std::vector<float> * bias_vec_out) {
        const std::string pre_name = resolve_name(NemoChonkRole::FfnPreExpNorm);
        if (!optional_pre_exp_norm || g.tensors.count(pre_name) > 0) {
            lw.ffn_pre_exp_norm = load_named_vec(pre_name);
        }
        if (gate_raw_out) gate_raw_out->clear();
        lw.moe_pre_fused = try_load_fused_named({
            {NemoChonkRole::FfnGateInp}, {NemoChonkRole::FfnLatentDown},
        }, resolve_name, label, gate_raw_out);
        if (!lw.moe_pre_fused.p) {
            std::vector<char> k0, k1;
            lw.router = load_named_mat(resolve_name(NemoChonkRole::FfnGateInp), false, 0, false, gate_raw_out, true, &k0);
            lw.latent_down = load_named_mat(resolve_name(NemoChonkRole::FfnLatentDown), false, 0, false, nullptr, false, &k1);
            lw.moe_pre_a8_share = !k0.empty() && k0 == k1;
            if (lw.moe_pre_a8_share) note_shared_a8(lw.router);
        }
        const std::string bias_name = resolve_name(NemoChonkRole::ExpProbsBias);
        if (bias_vec_out) {
            *bias_vec_out = read_f32_fast(bias_name);
            lw.router_bias = load_f32_vec(*bias_vec_out);
        } else {
            lw.router_bias = load_named_vec(bias_name);
        }
        lw.latent_up = load_named_mat(resolve_name(NemoChonkRole::FfnLatentUp));
        lw.routed_norm = load_named_vec(resolve_name(NemoChonkRole::FfnRoutedNorm));
        if (cfg.n_expert_shared > 0) {
            lw.shared_up = load_named_mat(resolve_name(NemoChonkRole::FfnUpShexp));
            lw.shared_down = load_named_mat(resolve_name(NemoChonkRole::FfnDownShexp));
        }
    };

    if (lo == 0 || (hi == cfg.n_layer && mtp_enabled)) {
        embedding.open(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::TokenEmbd));
    }
    if (hi == cfg.n_layer) {
        head = load_role_mat(-1, NemoChonkRole::Output, false, 0, /*is_lm_head=*/true);
        output_norm = load_role_vec(-1, NemoChonkRole::OutputNorm);
        hc_head_read = load_f32_vec(timed_cfg_vec([&] { return nemochonk_load_hc_read(g, cfg, -1, NemoChonkRole::HcHeadRead); }));
    }

    int gdp_count = 0, attn_count = 0, moe_count = 0;
    moe_static_order.clear();
    std::vector<float> gate_deq_scratch;
    auto record_static_prior = [&](const std::string & gate_name,
                                   const std::vector<char> * pre_gate_raw,
                                   const std::vector<float> * pre_bias_v,
                                   const std::string & bias_name) {
        std::vector<float> local_bias;
        const std::vector<float> * bias_ptr = pre_bias_v;
        if (!bias_ptr && g.tensors.find(bias_name) != g.tensors.end()) {
            local_bias = read_f32_fast(bias_name);
            bias_ptr = &local_bias;
        }
        std::vector<float> row_l2;
        const auto itg = g.tensors.find(gate_name);
        if (itg != g.tensors.end() && itg->second.ne.size() >= 2 &&
            int(itg->second.ne[1]) == cfg.n_expert && itg->second.ne[0] > 0) {
            try {
                const char * g_data = nullptr;
                size_t g_size = 0;
                if (pre_gate_raw && pre_gate_raw->size() == size_t(itg->second.bytes)) {
                    g_data = pre_gate_raw->data();
                    g_size = pre_gate_raw->size();
                } else {
                    read_tensor_into(itg->second, role_raw_scratch);
                    g_data = role_raw_scratch.data();
                    g_size = role_raw_scratch.size();
                }
                const int cols_g = int(itg->second.ne[0]);
                const int rows_g = int(itg->second.ne[1]);
                gate_deq_scratch.resize(size_t(rows_g) * size_t(cols_g));
                dequantize_host_rows(itg->second.type, g_data, g_size, gate_deq_scratch.data(), rows_g, cols_g);
                row_l2.assign(size_t(rows_g), 0.0f);
                for (int e = 0; e < rows_g; ++e) {
                    const float * rp = gate_deq_scratch.data() + size_t(e) * size_t(cols_g);
                    double s2 = 0.0;
                    for (int c = 0; c < cols_g; ++c) s2 += double(rp[c]) * double(rp[c]);
                    row_l2[size_t(e)] = float(std::sqrt(s2));
                }
            } catch (...) {
                row_l2.clear();
            }
        }
        const float * bp = (bias_ptr && int(bias_ptr->size()) == cfg.n_expert) ? bias_ptr->data() : nullptr;
        const float * lp = int(row_l2.size()) == cfg.n_expert ? row_l2.data() : nullptr;
        moe_static_order.push_back(nemochonk_static_expert_order(
            bp, lp, cfg.n_expert, cfg.n_expert_used, cfg.router_bias_on_logits));
    };

    local.reserve(size_t(hi - lo));
    std::vector<char> gate_raw_cache;
    for (int blk = lo; blk < hi; ++blk) {
        const auto & lc = cfg.layers[size_t(blk)];
        auto & w = local.emplace_back();
        w.is_gdp = lc.is_gdp;
        w.has_dense_ffn = lc.has_dense_ffn;
        w.has_moe = lc.has_moe;

        w.attn_norm = load_role_vec(blk, NemoChonkRole::AttnNorm);
        w.hc_attn_read = load_f32_vec(timed_cfg_vec([&] { return nemochonk_load_hc_read(g, cfg, blk, NemoChonkRole::HcAttnRead); }));
        w.hc_attn_write = load_f32_vec(timed_cfg_vec([&] { return nemochonk_load_hc_write(g, cfg, blk, NemoChonkRole::HcAttnWrite); }));
        w.hc_attn_mix = load_f32_vec(timed_cfg_vec([&] { return nemochonk_load_hc_mix(g, cfg, blk, NemoChonkRole::HcAttnMix); }));

        if (lc.is_gdp) {
            w.gdp_idx = gdp_count++;
            w.gdp_fused = try_load_fused(blk, {
                {NemoChonkRole::AttnQ, false, 0},
                {NemoChonkRole::AttnK, true, cfg.gdp_dk},
                {NemoChonkRole::AttnV, true, cfg.gdp_dv},
                {NemoChonkRole::AttnGate, false, 0},
                {NemoChonkRole::SsmAlpha, false, 0},
                {NemoChonkRole::SsmBeta, true, 1},
            });
            if (!w.gdp_fused.p) {
                const auto q_it = g.tensors.find(nemochonk_tensor_name(cfg, blk, NemoChonkRole::AttnQ));
                if (q_it != g.tensors.end() && gguf_is_fitq2(q_it->second.type)) {
                    w.gdp_qkvg_fused = try_load_fused(blk, {
                        {NemoChonkRole::AttnQ, false, 0},
                        {NemoChonkRole::AttnK, true, cfg.gdp_dk},
                        {NemoChonkRole::AttnV, true, cfg.gdp_dv},
                        {NemoChonkRole::AttnGate, false, 0},
                    });
                }
                std::vector<std::vector<char>> gdp_keys(6);
                if (!w.gdp_qkvg_fused.p) {
                    w.gdp_qk_fused = try_load_fused(blk, {
                        {NemoChonkRole::AttnQ, false, 0},
                        {NemoChonkRole::AttnK, true, cfg.gdp_dk},
                    });
                    w.gdp_v_fused = try_load_fused(blk, {
                        {NemoChonkRole::AttnV, true, cfg.gdp_dv},
                        {NemoChonkRole::AttnGate, false, 0},
                        {NemoChonkRole::SsmAlpha, false, 0},
                        {NemoChonkRole::SsmBeta, true, 1},
                    });
                    if (!w.gdp_qk_fused.p) {
                        w.wq = load_role_mat(blk, NemoChonkRole::AttnQ, false, 0, false, nullptr, &gdp_keys[0]);
                        w.wk = load_role_mat(blk, NemoChonkRole::AttnK, /*reorder_hh=*/true, cfg.gdp_dk, false, nullptr, &gdp_keys[1]);
                    }
                    if (!w.gdp_v_fused.p) {
                        w.gdp_vg_fused = try_load_fused(blk, {
                            {NemoChonkRole::AttnV, true, cfg.gdp_dv},
                            {NemoChonkRole::AttnGate, false, 0},
                        });
                        if (!w.gdp_vg_fused.p) {
                            w.wv = load_role_mat(blk, NemoChonkRole::AttnV, /*reorder_hh=*/true, cfg.gdp_dv, false, nullptr, &gdp_keys[2]);
                            w.wg = load_role_mat(blk, NemoChonkRole::AttnGate, false, 0, false, nullptr, &gdp_keys[3]);
                        }
                    }
                }
                if (w.gdp_qkvg_fused.p || !w.gdp_v_fused.p) {
                    w.gdp_ab_fused = try_load_fused(blk, {
                        {NemoChonkRole::SsmAlpha, false, 0},
                        {NemoChonkRole::SsmBeta, true, 1},
                    });
                    if (!w.gdp_ab_fused.p) {
                        w.w_alpha = load_role_mat(blk, NemoChonkRole::SsmAlpha, false, 0, false, nullptr, &gdp_keys[4]);
                        w.w_beta = load_role_mat(blk, NemoChonkRole::SsmBeta, /*reorder_hh=*/true, 1, false, nullptr, &gdp_keys[5]);
                    }
                }
                w.mixer_a8_share = a8_share_mask(gdp_keys);
                if (w.mixer_a8_share) {
                    const Mat * const ms[6] = {&w.wq, &w.wk, &w.wv, &w.wg, &w.w_alpha, &w.w_beta};
                    for (int i = 0; i < 6; ++i)
                        if (w.mixer_a8_share & (1u << i)) { note_shared_a8(*ms[i]); break; }
                }
            }
            w.wo = load_role_mat(blk, NemoChonkRole::AttnOut);
            w.ssm_a = load_f32_vec(timed_cfg_vec([&] { return nemochonk_load_ssm_a(g, cfg, blk); }));
            w.dt_bias = load_role_vec(blk, NemoChonkRole::SsmDtBias);
            w.conv_w = load_f32_vec(timed_cfg_vec([&] { return nemochonk_load_conv1d(g, cfg, blk); }));
            w.ssm_norm = load_role_vec(blk, NemoChonkRole::SsmNorm);
        } else {
            w.attn_idx = attn_count++;
            load_dsa_weights(w, [&](NemoChonkRole r) { return nemochonk_tensor_name(cfg, blk, r); }, "fused");
        }

        if (lc.has_dense_ffn || lc.has_moe) {
            w.ffn_norm = load_role_vec(blk, NemoChonkRole::FfnNorm);
            w.hc_ffn_read = load_f32_vec(timed_cfg_vec([&] { return nemochonk_load_hc_read(g, cfg, blk, NemoChonkRole::HcFfnRead); }));
            w.hc_ffn_write = load_f32_vec(timed_cfg_vec([&] { return nemochonk_load_hc_write(g, cfg, blk, NemoChonkRole::HcFfnWrite); }));
            w.hc_ffn_mix = load_f32_vec(timed_cfg_vec([&] { return nemochonk_load_hc_mix(g, cfg, blk, NemoChonkRole::HcFfnMix); }));
            if (lc.has_dense_ffn) {
                w.ffn_up = load_role_mat(blk, NemoChonkRole::FfnUp);
                w.ffn_down = load_role_mat(blk, NemoChonkRole::FfnDown);
            } else {
                w.moe_idx = moe_count++;
                w.hc_moe_read = load_f32_vec(timed_cfg_vec([&] { return nemochonk_load_hc_read(g, cfg, blk, NemoChonkRole::HcMoeRead); }));
                std::vector<float> bias_vec;
                load_moe_weights(w, [&](NemoChonkRole r) { return nemochonk_tensor_name(cfg, blk, r); },
                                 "fused", /*optional_pre_exp_norm=*/false, &gate_raw_cache, &bias_vec);
                record_static_prior(nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnGateInp),
                                    &gate_raw_cache, &bias_vec,
                                    nemochonk_tensor_name(cfg, blk, NemoChonkRole::ExpProbsBias));
            }
        }
    }

    if (hi == cfg.n_layer && mtp_enabled) {
        auto mtp_name = [&](NemoChonkRole r) { return nemochonk_mtp_tensor_name(cfg, r); };
        mtp.loaded = true;
        mtp.enorm = load_named_vec(mtp_name(NemoChonkRole::MtpEnorm));
        mtp.hnorm = load_named_vec(mtp_name(NemoChonkRole::MtpHnorm));
        mtp.eh_proj = load_named_mat(mtp_name(NemoChonkRole::MtpEhProj));
        mtp.final_norm = load_named_vec(mtp_name(NemoChonkRole::MtpFinalNorm));

        auto & mw = mtp.layer;
        mw.is_gdp = false;
        mw.has_dense_ffn = false;
        mw.has_moe = true;
        mw.attn_idx = attn_count++;
        mw.moe_idx = moe_count++;
        mw.attn_norm = load_named_vec(mtp_name(NemoChonkRole::AttnNorm));
        load_dsa_weights(mw, mtp_name, "mtp_fused");
        mw.ffn_norm = load_named_vec(mtp_name(NemoChonkRole::FfnNorm));
        std::vector<float> mtp_bias_vec;
        load_moe_weights(mw, mtp_name, "mtp_fused", /*optional_pre_exp_norm=*/true, &gate_raw_cache, &mtp_bias_vec);
        record_static_prior(nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnGateInp),
                            &gate_raw_cache, &mtp_bias_vec,
                            nemochonk_mtp_tensor_name(cfg, NemoChonkRole::ExpProbsBias));
    }

    {
        const auto tf0 = std::chrono::steady_clock::now();
        upload_stager.flush();
        upload_stager.release();
        upload_accum_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
    }

    n_local_moe = moe_count;
    gdp_states.resize(size_t(gdp_count));
    attn_caches.resize(size_t(attn_count));
    dequant_half_max_elems = max_dq;
    dequant_half_elems = need_perm_dequant ? max_dq : 0u;

    // Drop only the dense byte ranges faulted during load_weights (avoiding a 38 GB full-file page walk).
    {
        const auto td0 = std::chrono::steady_clock::now();
        for (const auto & [path, range] : shard_ranges) {
            auto it = shard_readers.find(path);
            if (it != shard_readers.end() && it->second && it->second->ok() && range.second > range.first) {
                (void)it->second->drop_cache(range.first, range.second - range.first);
            }
        }
        read_accum_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    const double lw_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lw0).count();
    load_timings.file_read_ms = read_accum_ms;
    load_timings.h2d_upload_ms = upload_accum_ms;
    load_timings.repack_ms = std::max(0.0, lw_wall_ms - read_accum_ms - upload_accum_ms);
    if (dense_requant_count > 0 && (!tp || tp->rank() == 0)) {
        const char * dq_name = dense_quant_mode == NemoChonkDenseQuant::Q8_0 ? "q8_0"
                             : dense_quant_mode == NemoChonkDenseQuant::Fp8  ? "fp8"
                                                                             : "nvfp4";
        std::fprintf(stderr, "nemochonk: dense-quant %s (%zu matrices, %.1f -> %.1f MiB)\n", dq_name,
                     dense_requant_count, double(dense_requant_src_bytes) / double(size_t(1) << 20),
                     double(dense_requant_dst_bytes) / double(size_t(1) << 20));
    }
}

void NemoChonkCuda::allocate_state() {
    const size_t C = size_t(chunk);
    const size_t W = size_t(pf_chunk);
    const size_t H = size_t(cfg.hidden);
    const size_t S = size_t(cfg.hc_mult);
    const size_t L = size_t(cfg.moe_latent_dim);
    const size_t K = size_t(cfg.n_expert_used);
    const size_t E = size_t(cfg.n_expert);
    const size_t F_dense = size_t(std::max(1, cfg.ff_dense_default));
    const size_t F_exp = size_t(std::max(1, cfg.max_ff_exp()));
    const size_t F_sh = size_t(std::max({1, cfg.shared_ff(), mtp.loaded ? cfg.mtp_ff() : 0}));

    // Per-GDP-layer persistent recurrent states
    const size_t conv_elems = size_t(cfg.gdp_conv_channels()) * size_t(cfg.gdp_conv_k - 1);
    const size_t s_elems = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk) * size_t(cfg.gdp_dv);
    gdp_state_bytes_total = 0;
    for (auto & gs : gdp_states) {
        gs.conv = alloc<float>(conv_elems);
        gs.s = alloc<float>(s_elems);
        gdp_state_bytes_total += (conv_elems + s_elems) * sizeof(float);
    }
    kv_bytes_total = gdp_state_bytes_total;

    // Per-DSA-layer persistent KV + indexer K caches via src/kv KvMemory (AGENTS.md Rule 4).
    // On VMM-capable GPUs with capacity > 16K, reserve full contiguous VA and map 16K initially so
    // short/medium prompts devote the spare VRAM (~5.2 GiB at 400K) to MoE expert banks.
    if (!attn_caches.empty()) {
        kv_memory = make_kv_memory(s());
        const int n_attn = int(attn_caches.size());
        const size_t kv_row_b = size_t(cfg.head_dim) * sizeof(__nv_bfloat16);
        const size_t ik_row_b = size_t(cfg.idx_head_dim) * sizeof(__nv_bfloat16);
        const int init_rows = int(std::min<uint32_t>(capacity, uint32_t(kNemoChonkLazyKvInitRows)));
        dsa_kv.init(*kv_memory, n_attn, int(capacity), kv_row_b, kv_row_b, init_rows);
        dsa_ik_kv.init(*kv_memory, n_attn, int(capacity), ik_row_b, 0, init_rows);
        for (int i = 0; i < n_attn; ++i) {
            attn_caches[size_t(i)].k = static_cast<__nv_bfloat16 *>(dsa_kv.base(i, true));
            attn_caches[size_t(i)].v = static_cast<__nv_bfloat16 *>(dsa_kv.base(i, false));
            attn_caches[size_t(i)].ik = static_cast<__nv_bfloat16 *>(dsa_ik_kv.base(i, true));
        }
        const size_t kv_dev_b = dsa_kv.mapped_bytes() + dsa_ik_kv.mapped_bytes();
        kv_bytes_total += kv_dev_b;
        require_vram_room(1, "NemoChonk K/V");
    }
    reset_recurrent_state();

    // Activation scratch (gate optional buffers on local layer presence to save VRAM)
    const bool any_dense = std::any_of(local.begin(), local.end(), [](const NemoChonkLayer & l) { return l.has_dense_ffn; });
    const bool any_gdp_fused = std::any_of(local.begin(), local.end(), [](const NemoChonkLayer & l) {
        return l.gdp_fused.p != nullptr || l.gdp_qkvg_fused.p != nullptr || l.gdp_qk_fused.p != nullptr ||
               l.gdp_v_fused.p != nullptr || l.gdp_vg_fused.p != nullptr || l.gdp_ab_fused.p != nullptr;
    });
    const bool any_gdp_full_fused = std::any_of(local.begin(), local.end(), [](const NemoChonkLayer & l) {
        return l.gdp_fused.p != nullptr;
    });
    const bool any_gdp_qkvg_fused = std::any_of(local.begin(), local.end(), [](const NemoChonkLayer & l) {
        return l.gdp_qkvg_fused.p != nullptr;
    });
    const bool any_dsa_fused = std::any_of(local.begin(), local.end(), [](const NemoChonkLayer & l) {
        return l.dsa_fused.p != nullptr || l.dsa_qkv_fused.p != nullptr || l.dsa_idx_fused.p != nullptr;
    }) || (mtp.loaded && (mtp.layer.dsa_fused.p != nullptr || mtp.layer.dsa_qkv_fused.p != nullptr ||
                          mtp.layer.dsa_idx_fused.p != nullptr));
    const bool any_moe_fused = std::any_of(local.begin(), local.end(), [](const NemoChonkLayer & l) { return l.moe_pre_fused.p != nullptr; }) ||
                               (mtp.loaded && mtp.layer.moe_pre_fused.p != nullptr);
    const bool need_ffn_hid = any_dense || (n_local_moe > 0 && cfg.n_expert_shared > 0);
    const size_t F_hid = any_dense && (n_local_moe > 0 && cfg.n_expert_shared > 0) ? std::max(F_dense, F_sh)
                       : any_dense ? F_dense
                       : F_sh;

    streams_buf = alloc<float>(W * S * H);
    x_buf = alloc<float>(C * H);
    y_buf = alloc<float>(C * H);
    if (n_local_moe > 0) {
        shortcut_buf = alloc<float>(C * H);
        if (cfg.n_expert_shared > 0) shared_buf = alloc<float>(C * H);
        routed_out_buf = shortcut_buf;  // disjoint lifetime (Stage 1 pre-router vs Stage 4 post-routed)
        lat_buf = alloc<float>(C * L);
        routed_norm_buf = alloc<float>(C * L);
        route_logits = alloc<float>(C * E);
        route_weights = alloc<float>(W * K);
        expert_ids = alloc<int>(W * K);
        decode_asg_ids = alloc<int>(W * K);
    }

    if (hi == cfg.n_layer) {
        scores = alloc<float>(size_t(kNemoChonkVerifyMax) * size_t(cfg.vocab));
    } else if (tp && tp->rank() == 0) {
        scores = alloc<float>(size_t(cfg.vocab));
    }
    next_token = alloc<int>(size_t(kNemoChonkVerifyMax));
    pinned_next_tokens = alloc_host<int>(size_t(kNemoChonkVerifyMax));

    size_t layer_scratch_b = 0;
    if (need_ffn_hid) layer_scratch_b = std::max(layer_scratch_b, C * F_hid * sizeof(float));
    // Union mutually-exclusive GDP and DSA per-layer mixer activations into one 256B-aligned buffer (+50 MiB/GPU).
    auto align256 = [](size_t n) noexcept { return (n + 255u) & ~size_t(255u); };
    auto layout_gdp = [&](char * base) -> size_t {
        if (gdp_states.empty()) return 0u;
        const size_t qd = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk);
        const size_t kd = size_t(cfg.gdp_r) * qd, vd = size_t(cfg.gdp_r) * size_t(cfg.gdp_inner);
        size_t off = 0;
        auto take_f = [&](size_t n) -> float * {
            float * p = base ? reinterpret_cast<float *>(base + off) : nullptr;
            off += align256(n * sizeof(float));
            return p;
        };
        float * q_raw = take_f(C * qd), * k_raw = take_f(C * kd), * v_raw = take_f(C * vd);
        float * q_act = take_f(C * qd), * k_act = take_f(C * kd), * v_act = take_f(C * vd);
        float * gate = take_f(C * size_t(cfg.gdp_inner)), * alpha = take_f(C * size_t(cfg.gdp_n_head));
        float * beta = take_f(C * size_t(cfg.gdp_r) * size_t(cfg.gdp_n_head)), * out = take_f(C * size_t(cfg.gdp_inner));
        if (base) {
            gdp_q_raw = q_raw; gdp_k_raw = k_raw; gdp_v_raw = v_raw;
            gdp_q_act = q_act; gdp_k_act = k_act; gdp_v_act = v_act;
            gdp_gate = gate; gdp_alpha = alpha; gdp_beta = beta; gdp_out = out;
        }
        return off;
    };
    auto layout_dsa = [&](char * base) -> size_t {
        if (attn_caches.empty()) return 0u;
        const size_t qd = size_t(cfg.n_head) * size_t(cfg.head_dim);
        const size_t hd = size_t(cfg.head_dim), id = size_t(cfg.idx_head_dim), ih = size_t(cfg.idx_n_head);
        size_t off = 0;
        auto take_f = [&](size_t n) -> float * {
            float * p = base ? reinterpret_cast<float *>(base + off) : nullptr;
            off += align256(n * sizeof(float));
            return p;
        };
        float * q = take_f(C * qd), * k = take_f(C * hd), * v = take_f(C * hd), * out = take_f(C * qd);
        float * x_ln = take_f(C * H), * ik_raw = take_f(C * id), * ik = take_f(C * id);
        float * iq = take_f(C * ih * id), * iw = take_f(C * ih);
        int * topk = base ? reinterpret_cast<int *>(base + off) : nullptr;
        off += align256(C * size_t(cfg.idx_top_k) * sizeof(int));
        if (base) {
            dsa_q = q; dsa_k = k; dsa_v = v; dsa_out = out;
            dsa_x_ln = x_ln; dsa_ik_raw = ik_raw; dsa_ik = ik;
            dsa_iq = iq; dsa_iw = iw; dsa_topk_ids = topk;
        }
        return off;
    };
    if (!gdp_states.empty() && any_gdp_fused) {
        const size_t qd = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk);
        const size_t kd = size_t(cfg.gdp_r) * qd, vd = size_t(cfg.gdp_r) * size_t(cfg.gdp_inner);
        const size_t gdp_qkvg_w = qd + kd + vd + size_t(cfg.gdp_inner);
        const size_t gdp_v_w = vd + size_t(cfg.gdp_inner) + size_t(cfg.gdp_n_head) + size_t(cfg.gdp_r) * size_t(cfg.gdp_n_head);
        const size_t gdp_full_w = qd + kd + gdp_v_w;
        const size_t need_el = any_gdp_full_fused
            ? (C * gdp_full_w)
            : std::max(gdp_full_w, C * std::max({qd + kd, gdp_v_w, any_gdp_qkvg_fused ? gdp_qkvg_w : size_t(0)}));
        layer_scratch_b = std::max(layer_scratch_b, need_el * sizeof(float));
    }
    if (!attn_caches.empty()) {
        const size_t qd = size_t(cfg.n_head) * size_t(cfg.head_dim);
        const size_t hd = size_t(cfg.head_dim), id = size_t(cfg.idx_head_dim), ih = size_t(cfg.idx_n_head);
        if (any_dsa_fused) layer_scratch_b = std::max(layer_scratch_b, C * (qd + 2u * hd + id + ih) * sizeof(float));
        const size_t idx_rows = size_t(std::min(chunk, kNemoChonkIdxChunk));
        if (capacity > 4096u) {
            const size_t topk_rows = (capacity > 16384u) ? idx_rows : std::min<size_t>(idx_rows, 8u);
            dsa_topk_scratch = alloc<uint32_t>(topk_rows * size_t(nemochonk_cuda::kDsaTopkScratchStride));
        }
        if ((cfg.n_head % 16) == 0 && cfg.head_dim == 256) {
            dsa_mqa_split_scratch = alloc<float>(size_t(nemochonk_cuda::kDsaMqaMaxSplitTokens) *
                                                 size_t(nemochonk_cuda::kDsaMqaMaxSplits) * size_t(cfg.n_head) *
                                                 size_t(nemochonk_cuda::kDsaMqaSplitStride));
        }
    }
    const size_t mixer_b = std::max(layout_gdp(nullptr), layout_dsa(nullptr));
    char * mixer_base = mixer_b ? static_cast<char *>(allocate(mixer_b)) : nullptr;
    if (mixer_base) {
        (void) layout_gdp(mixer_base);
        (void) layout_dsa(mixer_base);
    }

    // Matmul input conversion buffers (max dense projection input width across chunk tokens)
    const size_t max_in_cols = std::max({
        H,
        mtp.loaded ? 2u * H : size_t(0),
        n_local_moe > 0 ? L : size_t(0),
        need_ffn_hid ? F_hid : size_t(0),
        !attn_caches.empty() ? size_t(cfg.n_head) * size_t(cfg.head_dim) : size_t(0),
        !gdp_states.empty() ? size_t(cfg.gdp_inner) : size_t(0),
    });
    input_half_elems = C * max_in_cols;
    input_half = alloc<__half>(input_half_elems);
    if (any_bf16_dense) input_bf16 = alloc<__nv_bfloat16>(input_half_elems);
    // Warm up cuBLAS FP16/BF16 fatbins during load (16x16x16 into scratch) so the first wide prefill avoids ~140 ms JIT stall.
    if (blas && input_half && y_buf && max_in_cols >= 16) {
        const float one = 1.0f, zero = 0.0f;
        (void)cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16,
                           &one, input_half, CUDA_R_16F, 16, input_half, CUDA_R_16F, 16,
                           &zero, y_buf, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (input_bf16) {
            (void)cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16,
                               &one, input_bf16, CUDA_R_16BF, 16, input_bf16, CUDA_R_16BF, 16,
                               &zero, y_buf, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }
        (void)cudaGetLastError();
    }
    if (dequant_half_elems > 0) {
        dequant_half = alloc<__half>(dequant_half_elems);
    }
    if (any_i8_eligible_dense && prefill_int8_opt == 0 && (!tp || tp->rank() == 0)) {
        std::fprintf(stderr, "nemochonk: dense INT8 prefill disabled (--prefill-int8 off); using FP16 path\n");
    }
    if (i8_max_w > 0 && i8_max_rows > 0) {
        i8_gemm = std::make_unique<tqllm_cuda::Int8Gemm>();
        i8_gemm->init(i8_max_w, C * max_in_cols, i8_max_rows, int(C));
        i8_sw = alloc<float>(size_t(i8_max_rows));
        if (need_i8_dq_slab) {
            // Compact L2-warm FP16 slab (~8 MiB for typical hidden widths) for dequant_rows_h -> int8_quant_rows.
            i8_dq_slab_elems = std::min(i8_max_w, std::max(size_t(4) << 20, size_t(128) * max_in_cols));
            i8_dq_slab = alloc<__half>(i8_dq_slab_elems);
        }
    }
    if (fp8_max_w > 0 && fp8_max_rows > 0 && tqllm_cuda::Fp8Gemm::mxfp8_supported()) {
        fp8_gemm = std::make_unique<tqllm_cuda::Fp8Gemm>();
        fp8_gemm->init(fp8_max_w, C * max_in_cols, fp8_max_rows, int(C), /*resident_bytes=*/0);
    }
    if (any_nvfp4_dense && tqllm_cuda::nvfp4_mma_available()) {
        nvfp4_xcodes = alloc<uint8_t>(C * (max_in_cols / 2u));
        nvfp4_xscales = alloc<uint8_t>(C * (max_in_cols / 16u));
        nvfp4_xrow = alloc<float>(C);
    }

    if (n_local_moe > 0) {
        layer_scratch_b = std::max(layer_scratch_b, C * K * F_exp * sizeof(__nv_bfloat16));
    }
    // Disjoint-phase scratch union shared across sequential stages on stream s():
    //   1) Mixer fused projection (gdp_fused_out / dsa_fused_out)
    //   2) Dense / shared 2-mat FFN hidden (ffn_hid_buf)
    //   3) Routed MoE up output + in-place ClampedReluSqr BF16->FP16 (expert_up_b == expert_act_h)
    void * layer_scratch = layer_scratch_b ? allocate(layer_scratch_b) : nullptr;
    if (need_ffn_hid) ffn_hid_buf = static_cast<float *>(layer_scratch);
    if (!gdp_states.empty() && any_gdp_fused) gdp_fused_out = static_cast<float *>(layer_scratch);
    if (!attn_caches.empty() && any_dsa_fused) dsa_fused_out = static_cast<float *>(layer_scratch);

    if (n_local_moe > 0) {
        if (any_moe_fused) moe_pre_out = alloc<float>(C * (E + L));
        moe_slot_counts = alloc<int>(E); moe_slot_groups = alloc<int>(E * C); full_dev_slots = alloc<int>(C * K);
        const size_t max_small_asg = size_t(kNemoChonkCpuSmallMax) * K;
        const size_t dmap_elems = max_small_asg * size_t(tqllm_cuda::kDedupStride);
        dmap_gu = alloc<int>(dmap_elems); dmap_dn = alloc<int>(dmap_elems);
        expert_lat_h = alloc<__half>(C * L);
        expert_up_b = static_cast<__nv_bfloat16 *>(layer_scratch); expert_act_h = static_cast<__half *>(layer_scratch);
        expert_down_b = alloc<__nv_bfloat16>(C * K * L); expert_tmp_b = alloc<__nv_bfloat16>(K * L);
        pinned_experts = alloc_host<int>(C * K);
        pinned_slots_half = C * K;
        pinned_slots = alloc_host<int>(std::max(size_t(2) * C * K, max_small_asg));
        pinned_asg = alloc_host<int>(max_small_asg);
        pinned_dmap_gu = alloc_host<int>(dmap_elems); pinned_dmap_dn = alloc_host<int>(dmap_elems);
    }
    if (mtp.loaded) {
        mtp.h_trunk_buf = alloc<float>(C * H); mtp.h_prev_last = alloc<float>(H);
        mtp.x_buf = alloc<float>(C * H); mtp.cat_buf = alloc<float>(C * 2u * H);
        mtp.emb_buf = alloc<float>(C * H); mtp.h_cur = alloc<float>(H);
        mtp.h_in = alloc<float>(size_t(kNemoChonkVerifyMax) * H);
        mtp.pinned_embed = alloc_host<float>(C * H);
        mtp.d_draft_prob = alloc<float>(1); mtp.h_draft_prob = alloc_host<float>(1);
        mtp.d_prob_scratch = alloc<float>(nemochonk_cuda::kProbScratchFloats);
    }
    if (lo == 0) pinned_embed = alloc_host<float>(C * H);
    slab_alloc_active = false;
    slab_cursor.close_slab();
    active_slab_base = nullptr;
    init_decode_graphs();
}

}  // namespace tqllm
