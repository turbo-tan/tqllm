#include "nemochonk_cuda_impl.hpp"
#include "nemochonk_kernels.cuh"

#include "debug.hpp"
#include "dequant.hpp"
#include "device_caps.hpp"
#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "expert_bank_plan.hpp"
#include "formats/weight/nvfp4_mma_experts.cuh"
#include "os_file.hpp"
#include "quant_kernels.cuh"
#include "stacked_experts.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <tuple>

namespace tqllm {
namespace {

size_t elements(const GgufTensor & t) {
    return std::accumulate(t.ne.begin(), t.ne.end(), size_t(1), std::multiplies<>());
}

}  // namespace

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
    } else if (!t.built()) {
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

size_t NemoChonkCuda::current_process_vram_bytes() const {
    const size_t nvml_b = device_process_used_bytes();
    const size_t est_b = tracked_device_bytes + (bank ? bank->stats().device_bytes : 0u) + size_t(kNemoChonkCudaCtxFloorBytes);
    return std::max(nvml_b, est_b);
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
        size_t headroom = std::numeric_limits<size_t>::max();
        if (vram_cap_bytes > 0) {
            const size_t cur = current_process_vram_bytes();
            if (cur >= vram_cap_bytes || bytes > vram_cap_bytes - cur) {
                throw std::runtime_error("nemochonk: out of memory (--vram-budget " +
                                         std::to_string(vram_cap_bytes >> 20) + " MiB ceiling)");
            }
            headroom = vram_cap_bytes - cur;
        }
        const NemoChonkSlabStep step = slab_cursor.plan_alloc(bytes, headroom);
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
                tracked_device_bytes += step.new_slab_bytes;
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
        tracked_device_bytes += bytes;
        return ptr;
    }
    if (vram_cap_bytes > 0) {
        const size_t cur = current_process_vram_bytes();
        if (cur >= vram_cap_bytes || bytes > vram_cap_bytes - cur) {
            throw std::runtime_error("nemochonk: out of memory (--vram-budget " +
                                     std::to_string(vram_cap_bytes >> 20) + " MiB ceiling)");
        }
    }
    void * ptr = nullptr;
    nemochonk_check(cudaMalloc(&ptr, bytes), "allocating CUDA memory");
    NemoChonkAlloc owner(ptr);
    memory.push_back(std::move(owner));
    tracked_device_bytes += bytes;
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
    check_expert_slots();
}

NemoChonkCuda::NemoChonkCuda(const GgufFile & g, NemoChonkConfig config, uint32_t ctx, LayerRange range,
                             std::shared_ptr<TpComm> comm, size_t expert_budget, size_t keep_free,
                             size_t * planned_experts, size_t shared_host_avail, bool enable_mtp,
                             bool prompt_cache, int prefill_int8, size_t vram_cap_b,
                             NemoChonkDenseQuant dense_quant)
    : cfg(std::move(config)), capacity(ctx), lo(int(range.lo)), hi(int(range.hi)),
      tp(std::move(comm)), chunk(int(std::min<uint32_t>(ctx, uint32_t(nemochonk_debug_prefill_chunk(cfg.hidden))))),
      pf_chunk(chunk), mtp_enabled(enable_mtp), prompt_cache_on(prompt_cache),
      prefill_int8_opt(prefill_int8), vram_cap_bytes(vram_cap_b), dense_quant_mode(dense_quant) {
    if (ctx == 0 || ctx > uint32_t(std::numeric_limits<int>::max() / 2))
        throw std::invalid_argument("nemochonk: invalid context length " + std::to_string(ctx));
    if (lo < 0 || hi > cfg.n_layer || lo >= hi)
        throw std::invalid_argument("nemochonk: invalid layer range");
    if (mtp_enabled && !cfg.has_mtp)
        throw std::invalid_argument("nemochonk: --mtp requested but checkpoint has no MTP head");
    require_mma("NemoChonk (CUDA engine)");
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
    if (debug_on("nc_dual_stream")) enable_dual_stream_moe();
    mtp.draft_head = (std::max(0, tqllm::debug_int("nc_draft_head")) + 63) / 64 * 64;
    cudaEvent_t ev = nullptr;
    nemochonk_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "creating router CUDA event");
    route_ev.reset(ev);
    cudaEvent_t sev = nullptr;
    nemochonk_check(cudaEventCreateWithFlags(&sev, cudaEventBlockingSync | cudaEventDisableTiming),
                    "creating blocking sync CUDA event");
    sync_ev.reset(sev);
    cudaEvent_t cev = nullptr;
    nemochonk_check(cudaEventCreateWithFlags(&cev, cudaEventDisableTiming), "creating CPU-lane output CUDA event");
    cpu_out_ev.reset(cev);
    cudaEvent_t mev = nullptr;
    nemochonk_check(cudaEventCreateWithFlags(&mev, cudaEventBlockingSync | cudaEventDisableTiming),
                    "creating MTP embed CUDA event");
    mtp_embed_ev.reset(mev);
    for (int b = 0; b < 2; ++b) {
        cudaEvent_t lev = nullptr;
        nemochonk_check(cudaEventCreateWithFlags(&lev, cudaEventBlockingSync | cudaEventDisableTiming),
                        "creating prefill lot slot CUDA event");
        lot_slots_ev[size_t(b)].reset(lev);
    }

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
    allocate_state();
    if (debug_on("nc_async_repair")) enable_async_repair();
    prepare_verify_head(g, std::max(keep_free, kNemoChonkMinDecodeReserve));
    const size_t planned_exp = setup_experts(g, expert_budget, std::max(keep_free, kNemoChonkMinDecodeReserve), host_avail);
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
        for (int k = host_tier->chunks() - 1; k >= 0; --k) {
            if (char * m = host_tier->release_chunk_noexcept(k)) free_host_tier_chunk(k, m);
        }
    }
    // Destroy all CUDA resources while owner_dev is still active (member dtors run after dev_guard unwinds).
    sw_cache.release();
    bank.reset();
    host_tier.reset();
    pc_snap = PrefixSnap{};
    pc_sys = PrefixSnap{};
    pc_anchor = PrefixSnap{};
    dsa_kv.reset();
    dsa_ik_kv.reset();
    kv_memory.reset();
    i8_gemm.reset();
    blas.reset();
    for (auto & ev : x3_dedup_ev) ev.reset();
    for (auto & ev : lot_slots_ev) ev.reset();
    mtp_embed_ev.reset();
    cpu_out_ev.reset();
    sync_ev.reset();
    route_ev.reset();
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
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, owner_dev) != cudaSuccess || !pool) {
            (void)cudaGetLastError();
            return;
        }
        if (cudaMemPoolTrimTo(pool, 0) != cudaSuccess) (void)cudaGetLastError();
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
                              bool is_sensitive = false) -> Mat {
        int rows = 0, cols = 0;
        uint32_t type = 0;
        std::vector<char> & dst_buf = keep_raw ? *keep_raw : role_raw_scratch;
        read_named_raw_into(name, reorder_hh, hh_block, rows, cols, type, dst_buf);
        return upload_mat(dst_buf, type, rows, cols, name, is_lm_head, is_sensitive);
    };
    auto load_role_mat = [&](int blk, NemoChonkRole role, bool reorder_hh = false, int hh_block = 0,
                             bool is_lm_head = false, std::vector<char> * keep_raw = nullptr) -> Mat {
        return load_named_mat(nemochonk_tensor_name(cfg, blk, role), reorder_hh, hh_block, is_lm_head,
                              keep_raw, nemochonk_role_is_dense_quant_sensitive(role));
    };

    const int quant_fuse_max_rows = std::max({cfg.ff_dense_default, cfg.n_head * cfg.head_dim, cfg.ff_exp_default});
    constexpr size_t kX3MaxFusedParts = 4u;
    auto can_fuse_type = [](uint32_t ty, int cols) {
        if (ty == GGML_BF16 || ty == GGML_F16 || ty == GGML_F32) return true;
        if (ty == GGML_Q8_0) return (cols % 32) == 0;
        if (ty == GGML_IQ4_NL) return (cols % 128) == 0;
        if (ty == GGML_Q6_K) return (cols % 256) == 0;
        if (ty == GGML_X3) return (cols % 128) == 0;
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
        bool has_sensitive = false;
        for (const auto & p : parts) {
            if (nemochonk_role_is_dense_quant_sensitive(p.role)) has_sensitive = true;
            const auto & t = g.tensors.at(resolve_name(p.role));
            const int cols = int(t.ne[0]);
            if (!can_fuse_type(t.type, cols)) return {};
            const int rows = int(elements(t) / size_t(cols));
            if (t.type == GGML_X3 && (rows % 128) != 0) return {};
            if (first) { common_type = t.type; common_cols = cols; first = false; }
            else if (t.type != common_type || cols != common_cols) return {};
            total_rows += rows;
            total_bytes += size_t(t.bytes);
        }
        const bool will_quant = (dense_quant_mode != NemoChonkDenseQuant::Off) &&
                                (common_type == GGML_BF16 || common_type == GGML_F16);
        if (will_quant && has_sensitive) return {};
        if (common_type == GGML_X3 && parts.size() > kX3MaxFusedParts) return {};
        // Keep quantized fused projections within the unfused dense row bound so dequant_half never grows.
        const bool is_quant = (common_type != GGML_BF16 && common_type != GGML_F16 && common_type != GGML_F32);
        if ((is_quant || will_quant) && total_rows > quant_fuse_max_rows) return {};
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
        return upload_mat(fused_scratch, common_type, total_rows, common_cols, label, /*is_lm_head=*/false);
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
            if (!lw.dsa_qkv_fused.p) {
                lw.wq = load_named_mat(resolve_name(NemoChonkRole::AttnQ));
                lw.wk = load_named_mat(resolve_name(NemoChonkRole::AttnK));
                lw.wv = load_named_mat(resolve_name(NemoChonkRole::AttnV));
            }
            if (!lw.dsa_idx_fused.p) {
                lw.idx_wk = load_named_mat(resolve_name(NemoChonkRole::IdxAttnK), false, 0, false, nullptr, true);
                lw.idx_proj = load_named_mat(resolve_name(NemoChonkRole::IdxProj), false, 0, false, nullptr, true);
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
            lw.router = load_named_mat(resolve_name(NemoChonkRole::FfnGateInp), false, 0, false, gate_raw_out, true);
            lw.latent_down = load_named_mat(resolve_name(NemoChonkRole::FfnLatentDown));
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
                    w.wq = load_role_mat(blk, NemoChonkRole::AttnQ);
                    w.wk = load_role_mat(blk, NemoChonkRole::AttnK, /*reorder_hh=*/true, cfg.gdp_dk);
                }
                if (!w.gdp_v_fused.p) {
                    w.gdp_vg_fused = try_load_fused(blk, {
                        {NemoChonkRole::AttnV, true, cfg.gdp_dv},
                        {NemoChonkRole::AttnGate, false, 0},
                    });
                    w.gdp_ab_fused = try_load_fused(blk, {
                        {NemoChonkRole::SsmAlpha, false, 0},
                        {NemoChonkRole::SsmBeta, true, 1},
                    });
                    if (!w.gdp_vg_fused.p) {
                        w.wv = load_role_mat(blk, NemoChonkRole::AttnV, /*reorder_hh=*/true, cfg.gdp_dv);
                        w.wg = load_role_mat(blk, NemoChonkRole::AttnGate);
                    }
                    if (!w.gdp_ab_fused.p) {
                        w.w_alpha = load_role_mat(blk, NemoChonkRole::SsmAlpha);
                        w.w_beta = load_role_mat(blk, NemoChonkRole::SsmBeta, /*reorder_hh=*/true, 1);
                    }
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
    const size_t F_exp = size_t(std::max(1, cfg.ff_exp_default));
    const size_t F_max = std::max(F_dense, F_exp);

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
        kv_memory = make_cuda_kv_memory(s());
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
        tracked_device_bytes += kv_dev_b;
        if (vram_cap_bytes > 0 && current_process_vram_bytes() > vram_cap_bytes) {
            throw std::runtime_error("nemochonk: KV cache exceeds --vram-budget ceiling");
        }
    }
    reset_recurrent_state();

    // Activation scratch (gate optional buffers on local layer presence to save VRAM)
    const bool any_dense = std::any_of(local.begin(), local.end(), [](const NemoChonkLayer & l) { return l.has_dense_ffn; });
    const bool any_gdp_fused = std::any_of(local.begin(), local.end(), [](const NemoChonkLayer & l) {
        return l.gdp_fused.p != nullptr || l.gdp_qk_fused.p != nullptr || l.gdp_v_fused.p != nullptr ||
               l.gdp_vg_fused.p != nullptr || l.gdp_ab_fused.p != nullptr;
    });
    const bool any_gdp_full_fused = std::any_of(local.begin(), local.end(), [](const NemoChonkLayer & l) {
        return l.gdp_fused.p != nullptr;
    });
    const bool any_dsa_fused = std::any_of(local.begin(), local.end(), [](const NemoChonkLayer & l) {
        return l.dsa_fused.p != nullptr || l.dsa_qkv_fused.p != nullptr || l.dsa_idx_fused.p != nullptr;
    }) || (mtp.loaded && (mtp.layer.dsa_fused.p != nullptr || mtp.layer.dsa_qkv_fused.p != nullptr ||
                          mtp.layer.dsa_idx_fused.p != nullptr));
    const bool any_moe_fused = std::any_of(local.begin(), local.end(), [](const NemoChonkLayer & l) { return l.moe_pre_fused.p != nullptr; }) ||
                               (mtp.loaded && mtp.layer.moe_pre_fused.p != nullptr);
    const bool need_ffn_hid = any_dense || (n_local_moe > 0 && cfg.n_expert_shared > 0);
    const size_t F_hid = any_dense && (n_local_moe > 0 && cfg.n_expert_shared > 0) ? F_max
                       : any_dense ? F_dense
                       : F_exp;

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
        const size_t gdp_v_w = vd + size_t(cfg.gdp_inner) + size_t(cfg.gdp_n_head) + size_t(cfg.gdp_r) * size_t(cfg.gdp_n_head);
        const size_t gdp_full_w = qd + kd + gdp_v_w;
        const size_t need_el = any_gdp_full_fused
            ? (C * gdp_full_w)
            : std::max(gdp_full_w, C * std::max(qd + kd, gdp_v_w));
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
        if (dual_stream_moe && !expert_up_dec_b) {
            expert_up_dec_b = alloc<__nv_bfloat16>(size_t(kNemoChonkVerifyMax) * K * F_exp);
            expert_act_dec_h = reinterpret_cast<__half *>(expert_up_dec_b);
            expert_lu_half = alloc<__half>(size_t(kNemoChonkVerifyMax) * L);
        }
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
    }
    if (lo == 0) pinned_embed = alloc_host<float>(C * H);
    allocate_decode_scratch();
    slab_alloc_active = false;
    slab_cursor.close_slab();
    active_slab_base = nullptr;
    init_decode_graphs();
}

size_t NemoChonkCuda::setup_experts(const GgufFile & g, size_t budget, size_t keep_free, size_t host_avail) {
    // Account for mandatory lazy runtime buffers (GDP verify snapshots + initial DSA indexer scores) upfront;
    // indexer growth above kNemoChonkLazyKvInitRows shares lazy_kv_unmapped_b (+47 MiB/GPU permanent bank VRAM).
    size_t lazy_vram_reserve = 0, lazy_idx_unmapped_b = 0;
    if (!gdp_states.empty()) lazy_vram_reserve += gdp_states.size() * gdp_verify_snapshot_bytes_per_layer(cfg);
    if (!attn_caches.empty() && capacity > uint32_t(cfg.idx_top_k)) {
        const size_t max_idx_rows = size_t(std::min(chunk, kNemoChonkIdxChunk));
        const uint32_t init_r = (dsa_kv.lazy() || dsa_ik_kv.lazy()) ? std::min<uint32_t>(capacity, uint32_t(kNemoChonkLazyKvInitRows)) : capacity;
        lazy_vram_reserve += max_idx_rows * size_t(init_r) * sizeof(float);
        if (capacity > init_r) lazy_idx_unmapped_b = max_idx_rows * size_t(capacity - init_r) * sizeof(float);
    }
    const size_t lazy_kv_unmapped_b =
        (dsa_kv.full_bytes() - dsa_kv.mapped_bytes()) + (dsa_ik_kv.full_bytes() - dsa_ik_kv.mapped_bytes()) + lazy_idx_unmapped_b;
    if (n_local_moe == 0) return lazy_vram_reserve + lazy_kv_unmapped_b;

    struct ExpertProj {
        const MappedGguf * map = nullptr;
        std::shared_ptr<os::ReadFile> raw_file;
        std::function<std::vector<char>(uint64_t)> make_slice;
        std::function<void(uint64_t, char *, size_t, bool)> read_slice_body;
        std::string name;
        uint32_t type = 0;
        const WeightFormat * wf = nullptr;
        int rows = 0, cols = 0;
        size_t stride = 0, aux_stride = 0, dst_off = 0;
        std::shared_ptr<const std::vector<uint8_t>> slice_layouts;  // padded slots: each expert's trellis width
        bool down_col_major = false;
    };

    std::vector<size_t> slot_bytes(size_t(n_local_moe), 0);
    moe_res_first_eligible.assign(size_t(n_local_moe), 0);
    moe_tensor_names.assign(size_t(n_local_moe), {});
    bulk_warming_flag = std::make_shared<std::atomic<bool>>(false);
    auto projs = std::make_shared<std::vector<std::array<ExpertProj, 3>>>(size_t(n_local_moe));
    std::map<std::string, const MappedGguf *> shard;
    std::map<std::string, std::shared_ptr<os::ReadFile>> shard_raw;
    std::vector<std::tuple<const WeightFormat *, int, int, size_t>> warmed;
    bool tier_ok = true;
    bool any_float_experts = false;
    bool any_x3_experts = false;
    bool any_unbuffered_make_slice = false;

    auto setup_one_moe = [&](NemoChonkLayer & lw, const std::string & up_name, const std::string & dn_name) {
        const int mi = lw.moe_idx;
        moe_tensor_names[size_t(mi)] = {up_name, dn_name};
        const auto & tu = g.tensors.at(up_name);
        const auto & td = g.tensors.at(dn_name);

        const WeightFormat * wfu = nullptr;
        const WeightFormat * wfd = nullptr;
        size_t stu = 0, axu = 0, std_ = 0, axd = 0;
        const bool all_f32 = (tu.type == GGML_F32 && td.type == GGML_F32);
        const bool can_bank = !all_f32 &&
                              expert_proj_layout(tu, wfu, stu, axu) &&
                              expert_proj_layout(td, wfd, std_, axd);

        if (all_f32) {
            auto load_f32_exp = [&](const GgufTensor & t) -> Mat {
                const auto raw = g.read(t);
                const size_t ne = elements(t);
                return {upload(raw.data(), raw.size()), GGML_F32, int(ne / size_t(t.ne[0])), int(t.ne[0])};
            };
            lw.float_experts[0] = load_f32_exp(tu);
            lw.float_experts[1] = load_f32_exp(td);
            any_float_experts = true;
            return;
        }
        if (!can_bank) {
            throw std::runtime_error("nemochonk: unsupported routed expert weight layout for " +
                                     up_name + " / " + dn_name + " (GGML types " +
                                     std::to_string(tu.type) + ", " + std::to_string(td.type) +
                                     "; routed experts require a supported quantized expert format or all-F32)");
        }

        auto bind_proj = [&](int p, const std::string & tname, const GgufTensor & t,
                             const WeightFormat * wf, size_t st, size_t ax) {
            const int cols = int(t.ne[0]), rows = int(t.ne[1]);
            const auto wkey = std::make_tuple(wf, rows, cols, st);
            if (std::find(warmed.begin(), warmed.end(), wkey) == warmed.end()) {
                wf->warm_expert_bank(rows, cols, st);
                warmed.push_back(wkey);
            }
            if (t.slot_bytes) {
                if (!t.slice_layouts || !t.read_slice_body)
                    throw std::runtime_error("nemochonk: " + tname + " has padded expert slots without a slot reader");
                for (size_t e = 0; e < t.slice_layouts->size(); ++e)
                    if (!wf->expert_layout_supported((*t.slice_layouts)[e]))
                        throw std::runtime_error("nemochonk: expert " + std::to_string(e) + " of " + tname + " is stored at " +
                                                 std::to_string((*t.slice_layouts)[e] * 0.5).substr(0, 4) +
                                                 " bits per weight, a width this build has no expert kernels for");
                padded_expert_fmt = wf;
            }
            const MappedGguf * mapping = nullptr;
            std::shared_ptr<os::ReadFile> raw_file;
            std::function<std::vector<char>(uint64_t)> make_slice;
            std::function<void(uint64_t, char *, size_t, bool)> read_slice_body;
            if (t.make_slice) {
                make_slice = t.make_slice;
                read_slice_body = t.read_slice_body;
                if (!read_slice_body) any_unbuffered_make_slice = true;
            } else {
                const std::string & path = t.file.empty() ? g.path : t.file;
                auto & m = shard[path];
                if (!m) {
                    maps.push_back(std::make_unique<MappedGguf>(path));
                    m = maps.back().get();
                }
                mapping = m;
                auto & rf = shard_raw[path];
                if (!rf) {
                    rf = std::make_shared<os::ReadFile>(path);
                    if (rf->ok()) rf->advise_random();
                }
                raw_file = rf;
            }
            if (!wf->has_load_into() || (!mapping && !make_slice)) tier_ok = false;
            const size_t dst_off = slot_bytes[size_t(mi)];
            (*projs)[size_t(mi)][size_t(p)] = {
                mapping, std::move(raw_file), std::move(make_slice), std::move(read_slice_body),
                tname, t.type, wf, rows, cols, st, ax, dst_off, t.slice_layouts};
            slot_bytes[size_t(mi)] += st + ax;
        };

        // p = 0 (gate) intentionally empty for 2-matrix NemoChonk MoE; p = 1 (up), p = 2 (down).
        bind_proj(1, up_name, tu, wfu, stu, axu);
        bind_proj(2, dn_name, td, wfd, std_, axd);
        if (tu.type == GGML_X3 || td.type == GGML_X3) any_x3_experts = true;
        const WeightFormat * rfu = wfu ? wfu->runtime_expert_format() : nullptr;
        const WeightFormat * rfd = wfd ? wfd->runtime_expert_format() : nullptr;
        if (prefill_int8_opt != 0 &&
            ((rfu && tqllm_cuda::mmq_supports(rfu->expert_kernel_id(), int(tu.ne[0]))) ||
             (rfd && tqllm_cuda::mmq_supports(rfd->expert_kernel_id(), int(td.ne[0]))))) {
            any_mmq_experts = true;
        }
        moe_res_first_eligible[size_t(mi)] =
            (expert_gemm_eligible(tu.type, rfu) && expert_gemm_eligible(td.type, rfd)) ? 1 : 0;
    };

    for (int blk = lo; blk < hi; ++blk) {
        auto & lw = local[size_t(blk - lo)];
        if (!lw.has_moe) continue;
        setup_one_moe(lw, nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnUpExps),
                      nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnDownExps));
    }
    if (mtp.loaded) {
        setup_one_moe(mtp.layer, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnUpExps),
                      nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnDownExps));
    }

    if (any_float_experts) {
        const size_t C = size_t(chunk);
        const size_t K = size_t(cfg.n_expert_used);
        const size_t F = size_t(cfg.ff_exp_default);
        const size_t L = size_t(cfg.moe_latent_dim);
        expert_up_f = alloc<float>(C * K * F);
        expert_act_f = alloc<float>(C * K * F);
        routed_lat_f = alloc<float>(C * K * L);
    }

    bank_keep_free = keep_free;
    bank_budget_explicit = (budget > 0);
    const size_t slot_total = std::accumulate(slot_bytes.begin(), slot_bytes.end(), size_t(0));
    if (!slot_total) return lazy_vram_reserve + lazy_kv_unmapped_b;

    // Warm MMQ runtime state before measuring free VRAM so its module allocations do not eat into keep_free.
    if (any_mmq_experts) tqllm_cuda::mmq_warm();

    if (any_x3_experts) {
        x3_dedup_slice_ints = size_t(cfg.n_expert) * size_t(kNemoChonkCpuSmallMax);
        x3_dedup_groups_h = alloc_host<int>(size_t(kX3DedupRing) * x3_dedup_slice_ints);
        for (int b = 0; b < kX3DedupRing; ++b) {
            cudaEvent_t xev = nullptr;
            nemochonk_check(cudaEventCreateWithFlags(&xev, cudaEventBlockingSync | cudaEventDisableTiming),
                            "creating X3 dedup groups CUDA event");
            x3_dedup_ev[size_t(b)].reset(xev);
        }
    }

    const size_t n_banked = size_t(std::count_if(slot_bytes.begin(), slot_bytes.end(), [](size_t b) { return b != 0; }));
    const size_t padding = n_banked * kExpertBankMaxPadding + lazy_vram_reserve;

    size_t max_slot_b = 0, total_all_experts_b = 0;
    for (size_t sb : slot_bytes) {
        if (!sb) continue;
        max_slot_b = std::max(max_slot_b, sb);
        total_all_experts_b += sb * size_t(cfg.n_expert);
    }
    moe_slot_bytes = slot_bytes;
    max_moe_slot_bytes = max_slot_b;
    host_tier_total_experts_b = total_all_experts_b;

    size_t model_all_experts_b = 0;
    size_t first_trunk_slot_b = 0, mtp_slot_b = 0;
    auto add_model_experts = [&](const std::string & up_name, const std::string & dn_name, bool is_mtp) {
        const auto itu = g.tensors.find(up_name);
        const auto itd = g.tensors.find(dn_name);
        if (itu == g.tensors.end() || itd == g.tensors.end()) return;
        if (itu->second.type == GGML_F32 && itd->second.type == GGML_F32) return;
        const WeightFormat * wfu = nullptr;
        const WeightFormat * wfd = nullptr;
        size_t stu = 0, axu = 0, std_ = 0, axd = 0;
        if (expert_proj_layout(itu->second, wfu, stu, axu) && expert_proj_layout(itd->second, wfd, std_, axd)) {
            const size_t sb = stu + axu + std_ + axd;
            model_all_experts_b += sb * size_t(cfg.n_expert);
            if (is_mtp) mtp_slot_b = sb;
            else if (first_trunk_slot_b == 0) first_trunk_slot_b = sb;
        }
    };
    for (int blk = 0; blk < cfg.n_layer; ++blk) {
        if (!cfg.layers[size_t(blk)].has_moe) continue;
        add_model_experts(nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnUpExps),
                          nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnDownExps), false);
    }
    if (mtp_enabled && cfg.has_mtp) {
        add_model_experts(nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnUpExps),
                          nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnDownExps), true);
    }
    size_t model_total_b = 0;
    for (const auto & kv : g.tensors) model_total_b += size_t(kv.second.bytes);
    host_tier_model_experts_b = model_all_experts_b;
    host_tier_model_total_b = model_total_b;

    int coherent = 0;
    {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) {
            coherent = 0;
        }
    }
    const HostTierEnv ht_env = parse_host_tier_env(std::getenv("TQLLM_HOST_TIER"), "nemochonk");

    // Reserve CUDA host-mapping page-table VRAM (~4 MiB/GiB of pinned host tier) + CPU-lane buffers upfront
    // so lazy bank growth and fit_host_tier() never push free VRAM below keep_free (or above vram_cap_bytes).
    size_t free_vram = device_free_bytes();
    if (vram_cap_bytes > 0) {
        const size_t used_now = current_process_vram_bytes();
        const size_t cap_rem = vram_cap_bytes > used_now ? (vram_cap_bytes - used_now) : 0u;
        free_vram = std::min(free_vram, cap_rem);
    }
    const size_t avail_for_bank_full =
        budget > 0 ? budget
                   : (free_vram > keep_free + padding + lazy_kv_unmapped_b
                          ? free_vram - keep_free - padding - lazy_kv_unmapped_b
                          : 0);
    const bool likely_partial = avail_for_bank_full < total_all_experts_b;
    size_t tier_chunk_b = std::min(kNemoChonkHostTierChunk,
                                   std::max(size_t(16) << 20, total_all_experts_b));
    // Eliminate dead tail bytes per elastic chunk when all banked layers share one expert slot size
    // (e.g. Flash 422B MXFP4 11.156 MiB/expert -> 45 blocks = 502.03 MiB vs 512 MiB, saving ~1.95 GiB pinned RAM).
    if (tier_ok && max_slot_b > 0) {
        bool homogeneous = true;
        for (size_t sb : slot_bytes) {
            if (sb && sb != max_slot_b) { homogeneous = false; break; }
        }
        if (homogeneous && tier_chunk_b >= max_slot_b) {
            const size_t packed = (tier_chunk_b / max_slot_b) * max_slot_b;
            const size_t aligned = (packed + 4095u) & ~size_t(4095u);
            if (aligned <= tier_chunk_b && aligned >= max_slot_b) tier_chunk_b = aligned;
        }
    }
    std::vector<int> class_per_chunk(slot_bytes.size(), 0);
    if (tier_ok) {
        class_per_chunk = HostExpertTier::class_blocks_for(slot_bytes, tier_chunk_b);
        for (size_t mi = 0; mi < slot_bytes.size(); ++mi) {
            if (slot_bytes[mi] && class_per_chunk[mi] <= 0) {
                tier_ok = false;
                break;
            }
        }
    }
    const size_t min_class_blocks = size_t(std::max(cfg.n_expert_used * 2, 32));
    const size_t min_total_blocks = size_t(std::max(cfg.n_expert_used * n_local_moe, 64));
    const size_t total_blocks_per_chunk = tier_ok ? size_t(HostExpertTier::blocks_for(slot_bytes, tier_chunk_b)) : 0;
    host_tier_min_viable_chunks = tier_ok
        ? host_tier_min_chunks(min_total_blocks, total_blocks_per_chunk, slot_bytes, class_per_chunk, min_class_blocks)
        : std::numeric_limits<int>::max();

    const int local_ranks = std::max(1, tp ? tp->local_ranks() : 1);
    const int world_ranks = std::max(local_ranks, tp ? tp->world() : 1);
    const bool direct_io_ok = host_tier_os_direct_io_supported() && !any_unbuffered_make_slice;
    const bool model_exceeds_ram =
        host_ram_bytes() > 0 && std::max(model_all_experts_b, model_total_b) > host_ram_bytes();
    const bool high_ht_cap =
        nemochonk_host_tier_high_cap(uint64_t(model_all_experts_b), uint64_t(model_total_b), uint64_t(host_ram_bytes()));
    HostTierPlan ht_plan{};
    size_t cpu_lane_dev_vram = 0;
    size_t transient_scratch_vram = 0;
    size_t down_trans_vram = 0;
    int transient_slots = 0;
    cpu_pf_max_asg = nemochonk_cpu_pf_max_asg(pf_chunk, cfg.n_expert_used, kNemoChonkCpuSmallMax);
    // Reserve 16 MiB post-plan CUDA allocator/stream slack so bank/CPU-lane/scratch allocations below
    // never push device_free_bytes() - planned_exp below keep_free and trigger false --fit retries.
    constexpr size_t kPostPlanVramSlack = size_t(16) << 20;
    const size_t min_bank = slot_total * size_t(cfg.n_expert_used);
    const int cpu_threads = HostTierCpuExec::default_threads();
    HostTierCpuWidths padded_widths;  // over every padded layer: one CPU timing for the model, not one per layer
    {
        std::vector<uint8_t> up, dn;
        for (const auto & pr : *projs) {
            if (!pr[1].slice_layouts && !pr[2].slice_layouts) continue;
            // a projection that is uniform in this layer has one width; its slots are not padded and calibrate reads that size
            for (int e = 0; e < cfg.n_expert; ++e) {
                up.push_back(pr[1].slice_layouts ? (*pr[1].slice_layouts)[size_t(e)] : uint8_t(4));
                dn.push_back(pr[2].slice_layouts ? (*pr[2].slice_layouts)[size_t(e)] : uint8_t(4));
            }
        }
        padded_widths = HostTierCpuWidths::of(up, dn);
    }
    auto make_cpu_desc = [&](int mi, bool down_col_major) -> HostTierCpuLayerDesc {
        const auto & pr = (*projs)[size_t(mi)];
        HostTierCpuLayerDesc d{};
        d.up_type = pr[1].type;
        d.down_type = pr[2].type;
        d.piece[2] = pr[1].stride;
        d.piece[3] = pr[1].aux_stride;
        d.piece[4] = pr[2].stride;
        d.piece[5] = pr[2].aux_stride;
        d.activation = HostTierMoeAct::ClampedReluSqr;
        d.relu_clamp = cfg.relu_clamp;
        d.down_col_major = down_col_major;
        if (pr[1].slice_layouts || pr[2].slice_layouts) d.widths = padded_widths;
        return d;
    };
    auto layer_col_down_eligible = [&](int mi) -> bool {
        if (cpu_threads <= 0 || !slot_bytes[size_t(mi)]) return false;
        const auto & pr_d = (*projs)[size_t(mi)][2];
        if (!(pr_d.type == GGML_MXFP4 && pr_d.aux_stride > 0 && (pr_d.rows & 31) == 0 && (pr_d.cols & 31) == 0))
            return false;
        return HostTierCpuExec::supports_layer(make_cpu_desc(mi, /*down_col_major=*/true),
                                               cfg.moe_latent_dim, cfg.ff_exp_default);
    };
    bool want_col_down = false;
    bool all_col_down = true;
    for (int mi = 0; mi < n_local_moe; ++mi) {
        if (!slot_bytes[size_t(mi)]) continue;
        if (layer_col_down_eligible(mi)) want_col_down = true;
        else all_col_down = false;
    }
    if (!coherent && tier_ok && likely_partial && slot_total >= (size_t(1) << 20) && max_slot_b > 0) {
        const size_t min_bytes = min_total_blocks * max_slot_b;
        double rank_tier_w = 0.0, total_tier_w = 0.0;
        host_tier_deficit_weights(total_all_experts_b, model_all_experts_b, avail_for_bank_full, local_ranks,
                                  rank_tier_w, total_tier_w);
        const bool mtp_distinct_cls =
            mtp_enabled && cfg.has_mtp && mtp_slot_b > 0 && first_trunk_slot_b > 0 && mtp_slot_b != first_trunk_slot_b;
        if (local_ranks > 1 && local_ranks == world_ranks && model_exceeds_ram && cfg.n_layer > 0 && !mtp_distinct_cls) {
            const int mid_layer = cfg.n_layer / 2;
            constexpr double early_w = 1.18;
            constexpr double mtp_w = 0.58;
            double my_w = 0.0, all_w = 0.0;
            int my_moe_n = 0, all_moe_n = 0;
            for (int blk = 0; blk < cfg.n_layer; ++blk) {
                if (!cfg.layers[size_t(blk)].has_moe) continue;
                const double lw = (blk < mid_layer) ? early_w : 1.00;
                all_w += lw;
                ++all_moe_n;
                if (blk >= lo && blk < hi) { my_w += lw; ++my_moe_n; }
            }
            if (mtp_enabled && cfg.has_mtp) {
                all_w += mtp_w;
                ++all_moe_n;
                if (mtp.loaded) { my_w += mtp_w; ++my_moe_n; }
            }
            if (my_w > 0.0 && all_w > my_w && my_moe_n > 0 && all_moe_n > my_moe_n &&
                rank_tier_w > 0.0 && total_tier_w > rank_tier_w) {
                const double my_ent_mult = (my_w / all_w) / (double(my_moe_n) / double(all_moe_n));
                const double other_ent_mult = ((all_w - my_w) / all_w) / (double(all_moe_n - my_moe_n) / double(all_moe_n));
                const double other_def = total_tier_w - rank_tier_w;
                rank_tier_w *= my_ent_mult;
                total_tier_w = rank_tier_w + other_def * other_ent_mult;
            }
        }
        size_t tier_rank_b = total_all_experts_b;
        if (!high_ht_cap && local_ranks == 1) {
            const size_t est_bank_b = std::min(avail_for_bank_full, total_all_experts_b);
            const size_t est_proc_vram = current_process_vram_bytes() + est_bank_b + padding;
            tier_rank_b = std::min(
                total_all_experts_b,
                std::max(min_bytes,
                         nemochonk_cold_host_tier_target_bytes(total_all_experts_b, est_bank_b, est_proc_vram, tier_chunk_b)));
        }
        const size_t kPtBytesPerGib =
            (nemochonk_linux_thp_available() && host_ram_bytes() > (size_t(32) << 30))
                ? (size_t(2) << 20)   // 2 MiB THP + cudaHostRegister (~1.94 MiB/GiB)
                : (size_t(4) << 20);
        ht_plan = nemochonk_plan_host_tier(host_avail, host_ram_bytes(), tier_rank_b, model_all_experts_b,
                                           local_ranks, world_ranks, min_bytes, tier_chunk_b, kPtBytesPerGib,
                                           high_ht_cap, ht_env, is_wsl(), rank_tier_w, total_tier_w, direct_io_ok);
        if (ht_plan.elastic_chunks < host_tier_min_viable_chunks) {
            ht_plan.elastic_chunks = 0;
            ht_plan.want_bytes = 0;
            ht_plan.vram_overhead = 0;
        } else {
            if (cpu_threads > 0 && cpu_pf_max_asg > 0) {
                cpu_lane_dev_vram = cpu_pf_max_asg * (size_t(cfg.moe_latent_dim) * sizeof(__nv_bfloat16) + sizeof(int));
            }
            if (want_col_down) down_trans_vram = max_slot_b;
            const size_t base_overhead =
                keep_free + padding + lazy_kv_unmapped_b + ht_plan.vram_overhead + cpu_lane_dev_vram + down_trans_vram + kPostPlanVramSlack;
            const size_t bank_floor = budget > 0 ? budget : min_bank;
            const size_t spare_after_banks =
                (free_vram > base_overhead && (free_vram - base_overhead) > bank_floor)
                    ? ((free_vram - base_overhead) - bank_floor)
                    : 0;
            transient_slots = nemochonk_transient_scratch_slots(
                spare_after_banks, max_slot_b, kExpertBankMaxPadding, cfg.n_expert, cfg.n_expert_used);
            const size_t est_floor_budget =
                budget > 0 ? budget : (free_vram > base_overhead ? free_vram - base_overhead : 0);
            const bool est_nvme_spill =
                likely_partial &&
                (ht_plan.want_bytes > 0
                     ? tqllm::host_tier_partial_ram(ht_plan.want_bytes, total_all_experts_b, est_floor_budget)
                     : (model_all_experts_b > host_avail));
            if (all_col_down && est_nvme_spill && transient_slots >= 2) {
                // Sparse col-major decode under NVMe spill uses 0 transient scratch slots; borrow them transiently
                // during super-window prefill so +178.5 MiB/GPU goes to permanent VRAM expert banks (full-RAM
                // chunked-prefill models like Nano 95B retain permanent 8+8 transient scratch waves).
                sw_transient_slots = transient_slots;
                transient_slots = 0;
            } else if (transient_slots >= 2) {
                transient_scratch_vram = max_slot_b * size_t(transient_slots) + kExpertBankMaxPadding;
            }
        }
    }

    size_t padding_with_tier = padding + ht_plan.vram_overhead + cpu_lane_dev_vram + transient_scratch_vram + down_trans_vram + kPostPlanVramSlack;
    size_t floor_budget = budget;
    if (budget == 0) {
        if (free_vram <= keep_free + padding_with_tier + lazy_kv_unmapped_b + min_bank && transient_scratch_vram > 0) {
            transient_slots = 0;
            transient_scratch_vram = 0;
            padding_with_tier = padding + ht_plan.vram_overhead + cpu_lane_dev_vram + down_trans_vram + kPostPlanVramSlack;
        }
        if (free_vram <= keep_free + padding_with_tier + lazy_kv_unmapped_b + min_bank && ht_plan.elastic_chunks > 0) {
            // Drop optional host tier before failing VRAM fit on tight GPUs.
            ht_plan.elastic_chunks = 0;
            ht_plan.want_bytes = 0;
            ht_plan.vram_overhead = 0;
            cpu_lane_dev_vram = 0;
            down_trans_vram = 0;
            sw_transient_slots = 0;
            padding_with_tier = padding + kPostPlanVramSlack;
        }
        if (free_vram <= keep_free + padding_with_tier + lazy_kv_unmapped_b + min_bank)
            throw std::runtime_error("nemochonk: out of memory for MoE expert banks (reduce --context or add --split layer)");
        floor_budget = free_vram - keep_free - padding_with_tier - lazy_kv_unmapped_b;
        budget = free_vram - keep_free - padding_with_tier;
    } else {
        if (budget < min_bank) {
            throw std::runtime_error("nemochonk: expert_budget too small to hold active top-K experts");
        }
        if (transient_scratch_vram > 0 && free_vram <= keep_free + padding_with_tier + lazy_kv_unmapped_b + budget) {
            transient_slots = 0;
            transient_scratch_vram = 0;
        }
    }

    std::vector<double> spread(size_t(n_local_moe), mtp.loaded ? 1.0 : 0.0);
    if (mtp.loaded && mtp.layer.moe_idx >= 0) {
        // Under partial-RAM NVMe spill (e.g. Flash 422B), prioritize MTP VRAM residency so drafting avoids SSD stalls.
        const bool expect_nvme_spill =
            likely_partial &&
            (model_exceeds_ram ||
             (ht_plan.want_bytes > 0
                  ? tqllm::host_tier_partial_ram(ht_plan.want_bytes, total_all_experts_b, floor_budget)
                  : (model_all_experts_b > host_avail)));
        spread[size_t(mtp.layer.moe_idx)] = nemochonk_mtp_vram_spread(expect_nvme_spill);
    }
    moe_vram_spread = spread;
    host_tier_vram_overhead_b = ht_plan.vram_overhead;
    const auto plan = expert_layer_slots(budget, slot_bytes, spread, cfg.n_expert_used, cfg.n_expert);
    const auto floor_plan = (lazy_kv_unmapped_b > 0 && floor_budget < budget)
                                ? expert_layer_slots(floor_budget, slot_bytes, spread, cfg.n_expert_used, cfg.n_expert)
                                : plan;
    moe_floor_slots = floor_plan.slots;
    int min_floor = cfg.n_expert;
    for (size_t mi = 0; mi < slot_bytes.size(); ++mi) {
        if (slot_bytes[mi] > 0) min_floor = std::min(min_floor, floor_plan.slots[mi]);
    }
    kv_bank_floor_slots = std::max(cfg.n_expert_used, min_floor);
    // Charge lazy/unallocated VRAM in planned_exp, guaranteeing full-context fit even when lazy KV or
    // down_trans_dev allocates after setup_experts().
    size_t planned_exp = std::max(plan.bytes, floor_plan.bytes + lazy_kv_unmapped_b) + padding + down_trans_vram;
    host_tier_vram_bank_b = floor_plan.bytes;
    const int max_slots = *std::max_element(plan.slots.begin(), plan.slots.end());

    bool any_partial = false;
    size_t max_layer_bank_b = 0;
    for (size_t mi = 0; mi < slot_bytes.size(); ++mi) {
        if (slot_bytes[mi] && (plan.slots[mi] < cfg.n_expert || floor_plan.slots[mi] < cfg.n_expert)) any_partial = true;
        max_layer_bank_b = std::max(max_layer_bank_b, slot_bytes[mi] * size_t(plan.slots[mi]));
    }
    any_partial_moe = any_partial;
    if (tier_ok && any_partial) {
        const auto weighted_cpc = HostExpertTier::class_blocks_for(slot_bytes, tier_chunk_b, cfg.n_expert, plan.slots);
        const size_t weighted_bpc = size_t(HostExpertTier::blocks_for(slot_bytes, tier_chunk_b, cfg.n_expert, plan.slots));
        host_tier_min_viable_chunks = host_tier_min_chunks(
            min_total_blocks, weighted_bpc, slot_bytes, weighted_cpc, min_class_blocks);
    }

    const auto bulk_flag = bulk_warming_flag;
    const MixedExpertCache::Source source = [projs, bulk_flag](int mi, int expert) {
        std::array<ExpertPayload, 3> out{};
        out[0] = {0, {nullptr, 0}, {}};  // empty gate for 2-matrix MoE
        const bool is_bulk = bulk_flag && bulk_flag->load(std::memory_order_relaxed);
        for (int p = 1; p < 3; ++p) {
            const auto & src = (*projs)[size_t(mi)][size_t(p)];
            if (src.slice_layouts) {
                auto buf = std::make_shared<std::vector<char>>(src.stride);
                src.read_slice_body(uint64_t(expert), buf->data(), buf->size(), false);
                out[size_t(p)] = {src.type, {buf->data(), buf->size()}, std::move(buf)};
            } else if (src.make_slice) {
                auto buf = std::make_shared<std::vector<char>>(src.make_slice(uint64_t(expert)));
                out[size_t(p)] = {src.type, {buf->data(), buf->size()}, std::move(buf)};
            } else {
                const GgufBytes raw = src.map->expert(src.name, uint64_t(expert));
                std::shared_ptr<const void> drop_guard;
                if (!is_bulk) {
                    drop_guard = std::shared_ptr<const void>(
                        raw.data, [m = src.map, raw](const void *) { (void)m->discard_pages(raw); });
                }
                out[size_t(p)] = {src.type, raw, std::move(drop_guard)};
            }
        }
        return out;
    };

    // Under auto-fitted lazy KV, allow 1-layer temporary headroom in MixedExpertCache::budget so
    // rebuild_in_place() copies D2D during shrink_to_free/regrow without evicting peer banks or re-reading NVMe.
    // Steady-state banks remain strictly capped by set_layer_slots(caps).
    const size_t cache_budget =
        (!bank_budget_explicit && (dsa_kv.lazy() || dsa_ik_kv.lazy())) ? (budget + max_layer_bank_b) : budget;
    bank = std::make_unique<MixedExpertCache>(n_local_moe, cfg.n_expert, cfg.moe_latent_dim, cfg.ff_exp_default,
                                              max_slots, cache_budget, source, s());
    auto caps = plan.slots;
    for (int & cap : caps) cap = std::max(cap, 1);
    bank->set_layer_slots(caps);
    for (int mi = 0; mi < n_local_moe; ++mi)
        for (int p = 1; p < 3; ++p)
            if (const auto & lay = (*projs)[size_t(mi)][size_t(p)].slice_layouts) bank->set_expert_layouts(mi, p, lay);
    if (dsa_kv.lazy() || dsa_ik_kv.lazy()) {
        auto floor_caps = floor_plan.slots;
        for (int & fc : floor_caps) fc = std::max(fc, 1);
        bank->set_layer_tiers(floor_caps, keep_free);
    }
    bank_miss_stream = bank->set_miss_stream(miss_stream.get());
    bank->set_loader_miss_pipeline(true);
    bank->set_loader_drip(true);
    bank->set_adaptive_heat(true);

    // Pre-allocate tiny 2 KiB device slot_of tables for layers whose VRAM bank can hold all E experts (zero-sync GPU path).
    moe_full_slot_of_dev.assign(size_t(n_local_moe), nullptr);
    moe_full_gen.assign(size_t(n_local_moe), 0u);
    for (int mi = 0; mi < n_local_moe; ++mi) {
        if (slot_bytes[size_t(mi)] && plan.slots[size_t(mi)] >= cfg.n_expert) {
            moe_full_slot_of_dev[size_t(mi)] = alloc<int>(size_t(cfg.n_expert));
        }
    }

    // Optional elastic pinned HostExpertTier + HostTierCpuExec when VRAM holds a partial expert set.
    // Boost a dedicated-size-class MTP layer (e.g. MXFP4 MTP beside EXL3 trunk) so HostExpertTier covers
    // 100% of its non-VRAM experts (3 blocks/chunk >= 256 remaining slots) without wasting RAM on excess slots.
    std::vector<int> tier_vram_slots = plan.slots;
    if (mtp.loaded && mtp.layer.has_moe && mtp.layer.moe_idx >= 0 &&
        size_t(mtp.layer.moe_idx) < slot_bytes.size() && slot_bytes[size_t(mtp.layer.moe_idx)] > 0 &&
        tier_vram_slots[size_t(mtp.layer.moe_idx)] < cfg.n_expert) {
        const size_t mtp_sb = slot_bytes[size_t(mtp.layer.moe_idx)];
        int same_cls = 0;
        for (size_t sb : slot_bytes) if (sb == mtp_sb) ++same_cls;
        if (same_cls == 1) tier_vram_slots[size_t(mtp.layer.moe_idx)] /= 2;
    }
    bool use_deficit_class_weights = false;
    if (tier_ok && ht_plan.elastic_chunks > 0) {
        const auto weighted_per_chunk = HostExpertTier::class_blocks_for(
            slot_bytes, ht_plan.chunk_bytes, cfg.n_expert, tier_vram_slots);
        bool ok = true;
        for (size_t mi = 0; mi < slot_bytes.size(); ++mi) {
            if (slot_bytes[mi] && weighted_per_chunk[mi] <= 0) { ok = false; break; }
        }
        if (ok) {
            const size_t weighted_tot = size_t(HostExpertTier::blocks_for(
                slot_bytes, ht_plan.chunk_bytes, cfg.n_expert, tier_vram_slots));
            const int weighted_min_chunks = host_tier_min_chunks(
                min_total_blocks, weighted_tot, slot_bytes, weighted_per_chunk, min_class_blocks);
            if (weighted_min_chunks <= ht_plan.elastic_chunks) {
                class_per_chunk = weighted_per_chunk;
                host_tier_min_viable_chunks = weighted_min_chunks;
                use_deficit_class_weights = true;
            }
        }
    }
    if (any_partial && ht_plan.elastic_chunks >= host_tier_min_viable_chunks && ht_plan.elastic_chunks > 0) {
        planned_exp += ht_plan.vram_overhead;
        host_tier_reserve_b = ht_plan.reserve_bytes;
        host_tier_target_chunks = ht_plan.elastic_chunks;

        // On multi-GPU single-host partial-RAM splits, size HostExpertTier chunk metadata with +50%
        // elastic slot headroom (costs ~100 KiB of host metadata, zero pinned RAM until attached) so
        // closed-loop cross-rank rebalancing can transfer chunks from cold ranks to miss-heavy ranks.
        int tier_meta_chunks = ht_plan.elastic_chunks;
        if (local_ranks > 1 && local_ranks == world_ranks && ht_plan.chunk_bytes > 0) {
            const int blk_per_chunk = std::max(1, HostExpertTier::blocks_for(
                slot_bytes, ht_plan.chunk_bytes,
                use_deficit_class_weights ? cfg.n_expert : 0,
                use_deficit_class_weights ? tier_vram_slots : std::vector<int>{}));
            size_t total_rank_blocks = 0;
            for (size_t sb : slot_bytes) {
                if (sb) total_rank_blocks += size_t(cfg.n_expert);
            }
            const int rank_full_chunks = int((total_rank_blocks + size_t(blk_per_chunk) - 1u) / size_t(blk_per_chunk));
            const int grown = std::min(rank_full_chunks, (ht_plan.elastic_chunks * 3) / 2);
            tier_meta_chunks = std::max(ht_plan.elastic_chunks, grown);
        }

        const bool use_col_down = want_col_down;
        bool use_6part = use_col_down && direct_io_ok;
        bool use_14part = use_6part;
        if (use_col_down) {
            for (int mi = 0; mi < n_local_moe; ++mi) {
                if (!slot_bytes[size_t(mi)]) continue;
                const auto & pr_u = (*projs)[size_t(mi)][1];
                auto & pr_d = (*projs)[size_t(mi)][2];
                if (layer_col_down_eligible(mi)) {
                    pr_d.down_col_major = true;
                }
                if (!(pr_u.type == GGML_MXFP4 && pr_u.aux_stride > 0 && (pr_u.rows % 64) == 0 && (pr_u.cols % 32) == 0 &&
                      pr_d.down_col_major && (pr_d.rows % 128) == 0 && (pr_d.cols % 32) == 0 &&
                      !pr_u.make_slice && !pr_d.make_slice)) {
                    use_6part = false;
                    use_14part = false;
                } else if ((((size_t(pr_u.rows / 8) * size_t(pr_u.cols >> 1)) & 31u) != 0) ||
                           (pr_d.rows % (6 * 128)) != 0) {
                    use_14part = false;
                }
            }
            bank->set_host_tier_down_col_major(true);
        }

        const int up_parts = use_14part ? 8 : (use_6part ? 2 : 1);
        const int dn_parts = use_14part ? 6 : (use_6part ? 4 : 1);
        const int n_parts = up_parts + dn_parts;
        const bool multi_part = (n_parts > 2);
        const int hw_conc = std::max(1, int(std::thread::hardware_concurrency()));
        const int max_readers = use_14part ? 12 : (use_6part ? 10 : 8);
        const int readers = (multi_part || direct_io_ok)
                                ? std::max(1, std::min(max_readers, hw_conc))
                                : std::max(1, std::min(max_readers, hw_conc / local_ranks));
        auto load_part_impl = [projs, discard = host_tier_discard_pages, multi_part, up_parts, dn_parts](
                                  int mi, int expert, int part_idx, char * dst, bool allow_col_major) {
            // 2-part: 0=up, 1=down.
            // Multi-part (MXFP4): 0..up_parts-1=up row slices, up_parts..=down row slices
            // (14-part 8u+6d saturates NVMe QD on 1-2 decode misses and 6-way parallelizes col-major down transpose).
            const int p = (part_idx < up_parts) ? 1 : 2;
            const int slice_idx = (part_idx < up_parts) ? part_idx : (part_idx - up_parts);
            const int slice_cnt = (part_idx < up_parts) ? up_parts : dn_parts;
            thread_local std::vector<char> slice_buf;
            const bool drop_pages = discard && discard->load(std::memory_order_relaxed);
            const auto & pr = (*projs)[size_t(mi)][size_t(p)];
            char * dst_p = dst + pr.dst_off;
            char * dst_aux = pr.aux_stride ? (dst_p + pr.stride) : nullptr;
            if (pr.read_slice_body && !pr.aux_stride) {
                pr.read_slice_body(uint64_t(expert), dst_p, pr.stride, drop_pages);
                return;
            }
            const int r_step = pr.rows / slice_cnt;
            const int r0 = slice_idx * r_step;
            const int r1 = r0 + r_step;
            const size_t sub_raw_off = multi_part ? (size_t(r0) * size_t(pr.cols >> 5) * 17u) : 0u;
            const size_t sub_raw_len = multi_part ? (size_t(r_step) * size_t(pr.cols >> 5) * 17u) : 0u;
            GgufBytes raw{};
            bool used_direct = false;
            if (pr.make_slice) {
                slice_buf = pr.make_slice(uint64_t(expert));
                raw = {slice_buf.data(), slice_buf.size()};
            } else {
                if (drop_pages && pr.map && pr.raw_file && pr.raw_file->ok()) {
                    std::string fpath;
                    uint64_t foff = 0;
                    size_t fbytes = 0;
                    if (pr.map->expert_range(pr.name, uint64_t(expert), fpath, foff, fbytes) && fbytes > 0) {
                        const uint64_t req_off = foff + uint64_t(sub_raw_off);
                        const size_t req_len = multi_part ? sub_raw_len : fbytes;
                        if (sub_raw_off + req_len <= fbytes) {
                            constexpr size_t kAlign = 4096;
                            const uint64_t a_off = req_off & ~uint64_t(kAlign - 1);
                            const size_t head = size_t(req_off - a_off);
                            if (req_len <= std::numeric_limits<size_t>::max() - head - 2u * kAlign) {
                                const size_t a_len = (head + req_len + kAlign - 1) & ~(kAlign - 1);
                                const size_t need_buf = a_len + kAlign;
                                if (slice_buf.size() < need_buf) slice_buf.resize(need_buf);
                                const uintptr_t base = reinterpret_cast<uintptr_t>(slice_buf.data());
                                const size_t pad = (kAlign - (base & (kAlign - 1))) & (kAlign - 1);
                                char * aligned_dst = slice_buf.data() + pad;
                                const int64_t got = pr.raw_file->read_direct_at(aligned_dst, a_len, a_off);
                                if (got >= 0 && size_t(got) >= head + req_len) {
                                    raw = {aligned_dst + head, req_len};
                                    used_direct = true;
                                }
                            }
                        }
                    }
                }
                if (!raw.data && pr.map) {
                    const GgufBytes full_raw = pr.map->expert(pr.name, uint64_t(expert));
                    if (full_raw.data) {
                        if (multi_part && sub_raw_off + sub_raw_len <= full_raw.size) {
                            raw = {full_raw.data + sub_raw_off, sub_raw_len};
                        } else {
                            raw = full_raw;
                        }
                    }
                }
            }
            if (!raw.data) throw std::logic_error("nemochonk: host tier missing expert payload for " + pr.name);
            if (p == 2 && pr.down_col_major && allow_col_major) {
                const size_t need_raw = size_t(r_step) * size_t(pr.cols >> 5) * 17u;
                if (raw.size != need_raw || !dst_aux) {
                    throw std::logic_error("nemochonk: host tier MXFP4 col-major raw size mismatch for " + pr.name);
                }
                cpu::mxfp4_raw_to_col_rows(reinterpret_cast<const uint8_t *>(raw.data), pr.rows, pr.cols, r0, r1,
                                           reinterpret_cast<uint8_t *>(dst_p), reinterpret_cast<uint8_t *>(dst_aux));
            } else if (multi_part) {
                const size_t sub_w_off = size_t(r0) * size_t(pr.cols >> 1);
                const size_t sub_w_b = size_t(r_step) * size_t(pr.cols >> 1);
                const size_t sub_a_off = size_t(r0) * size_t(pr.cols >> 5);
                const size_t sub_a_b = size_t(r_step) * size_t(pr.cols >> 5);
                Mat m{};
                if (!pr.wf->load_into(raw.data, raw.size, r_step, pr.cols,
                                      dst_p + sub_w_off, sub_w_b, dst_aux ? (dst_aux + sub_a_off) : nullptr, sub_a_b, m)) {
                    throw std::logic_error("nemochonk: host tier load_into refused slice for " + pr.name);
                }
            } else {
                Mat m{};
                if (!pr.wf->load_into(raw.data, raw.size, pr.rows, pr.cols,
                                      dst_p, pr.stride, dst_aux, pr.aux_stride, m)) {
                    throw std::logic_error("nemochonk: host tier load_into refused " + pr.name);
                }
            }
            if (drop_pages && !used_direct && pr.map) (void)pr.map->discard_pages(raw);
        };
        auto load_part_fn = [load_part_impl](int mi, int expert, int part_idx, char * dst) {
            load_part_impl(mi, expert, part_idx, dst, /*allow_col_major=*/true);
        };
        auto load_fn = [load_part_fn, n_parts](int mi, int expert, char * dst) {
            for (int pt = 0; pt < n_parts; ++pt) load_part_fn(mi, expert, pt, dst);
        };
        host_tier = std::make_unique<HostExpertTier>(
            n_local_moe, cfg.n_expert, slot_bytes,
            nullptr, 0, std::move(load_fn), readers,
            ht_plan.chunk_bytes, tier_meta_chunks,
            use_deficit_class_weights ? cfg.n_expert : 0,
            use_deficit_class_weights ? tier_vram_slots : std::vector<int>{});
        host_tier_chunk_mmap_bytes.assign(size_t(tier_meta_chunks), 0u);
        host_tier->set_reader_low_priority(cpu_threads > 0);
        host_tier->set_part_loader(n_parts, std::move(load_part_fn));
        if (use_col_down) {
            host_tier->set_raw_part_loader([load_part_impl](int mi, int expert, int part_idx, char * dst) {
                load_part_impl(mi, expert, part_idx, dst, /*allow_col_major=*/false);
            });
        }
        if (transient_scratch_vram > 0 && transient_slots >= 2 && max_slot_b > 0) {
            const size_t scr_b = max_slot_b * size_t(transient_slots) + kExpertBankMaxPadding;
            const bool cap_ok = (vram_cap_bytes == 0) ||
                                (current_process_vram_bytes() + planned_exp + scr_b + keep_free <= vram_cap_bytes);
            if (cap_ok) {
                try {
                    if (bank->init_transient_scratch(transient_slots, max_slot_b)) {
                        tracked_device_bytes += scr_b;
                    }
                } catch (...) {
                    (void)cudaGetLastError();  // optional acceleration: degrade cleanly to 0 transient slots on OOM
                }
            }
        }
    }

    // Optional CPU-lane expert executor (runs cold MXFP4/K/IQ experts from pinned RAM with ClampedReluSqr)
    moe_cpu_desc.assign(size_t(n_local_moe), HostTierCpuLayerDesc{});
    moe_cpu_cost.assign(size_t(n_local_moe), HostTierCpuTiming{});
    moe_cpu_eligible.assign(size_t(n_local_moe), 0);
    if (host_tier && cpu_threads > 0) {
        int n_cpu = 0;
        for (int mi = 0; mi < n_local_moe; ++mi) {
            if (!slot_bytes[size_t(mi)] ||
                (plan.slots[size_t(mi)] >= cfg.n_expert && floor_plan.slots[size_t(mi)] >= cfg.n_expert)) continue;
            const HostTierCpuLayerDesc d = make_cpu_desc(mi, (*projs)[size_t(mi)][2].down_col_major);
            if (HostTierCpuExec::supports_layer(d, cfg.moe_latent_dim, cfg.ff_exp_default)) {
                moe_cpu_desc[size_t(mi)] = d;
                moe_cpu_eligible[size_t(mi)] = 1;
                ++n_cpu;
            }
        }
        if (n_cpu > 0 && cpu_pf_max_asg > 0) {
            const size_t small_tok = size_t(std::min(chunk, kNemoChonkCpuSmallMax));
            const size_t L = size_t(cfg.moe_latent_dim);
            pinned_cpu_x = alloc_host<__half>(size_t(pf_chunk) * L);
            pinned_cpu_out = alloc_host<uint16_t>(cpu_pf_max_asg * L);
            pinned_cpu_asg = alloc_host<int>(cpu_pf_max_asg);
            cpu_out_dev_b = alloc<__nv_bfloat16>(cpu_pf_max_asg * L);
            cpu_asg_dev_ids = alloc<int>(cpu_pf_max_asg);
            cpu_x_f32.resize(small_tok * L);
            cpu_exec = std::make_unique<HostTierCpuExec>(cfg.moe_latent_dim, cfg.ff_exp_default, cpu_threads);
        }
    }

    const int min_slots = *std::min_element(plan.slots.begin(), plan.slots.end());
    if (dsa_kv.lazy() || dsa_ik_kv.lazy()) {
        const int fl_min = *std::min_element(floor_plan.slots.begin(), floor_plan.slots.end());
        const int fl_max = *std::max_element(floor_plan.slots.begin(), floor_plan.slots.end());
        std::fprintf(stderr,
                     "nemochonk: blocks %d..%d (%d MoE), expert banks %d..%d/%d slots (%.2f GiB planned; lazy KV %u/%u, floor %d..%d)\n",
                     lo, hi - 1, n_local_moe, min_slots, max_slots, cfg.n_expert,
                     double(plan.bytes) / double(size_t(1) << 30),
                     unsigned(std::min<uint32_t>(capacity, uint32_t(kNemoChonkLazyKvInitRows))),
                     unsigned(capacity), fl_min, fl_max);
    } else {
        std::fprintf(stderr, "nemochonk: blocks %d..%d (%d MoE), expert banks %d..%d/%d slots (%.2f GiB planned)\n",
                     lo, hi - 1, n_local_moe, min_slots, max_slots, cfg.n_expert, double(plan.bytes) / double(size_t(1) << 30));
    }
    return planned_exp;
}

}  // namespace tqllm
