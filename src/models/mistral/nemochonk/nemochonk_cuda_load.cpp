#include "nemochonk_cuda_impl.hpp"
#include "nemochonk_kernels.cuh"

#include "dequant.hpp"
#include "device_caps.hpp"
#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "expert_bank_plan.hpp"
#include "os_file.hpp"
#include "quant_kernels.cuh"
#include "stacked_experts.hpp"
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
        file_ = std::make_shared<os::ReadFile>(path_);
        if (!file_->ok()) throw std::runtime_error("nemochonk: cannot open embedding file " + path_);
        file_->advise_random();
    } else {
        fallback_f32_ = nemochonk_read_f32_tensor(g, name);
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
    void * ptr = allocate(bytes);
    if (!bytes) return ptr;
    nemochonk_check(cudaMemcpyAsync(ptr, src, bytes, cudaMemcpyHostToDevice, s()), "uploading weights");
    nemochonk_check(cudaStreamSynchronize(s()), "waiting for weight upload");
    return ptr;
}

bool NemoChonkCuda::drain_streams() noexcept {
    const auto main_err = stream ? cudaStreamSynchronize(stream.get()) : cudaSuccess;
    const auto miss_err = bank_miss_stream ? cudaStreamSynchronize(bank_miss_stream)
                                           : (miss_stream ? cudaStreamSynchronize(miss_stream.get()) : cudaSuccess);
    const bool drip_ok = bank ? bank->quiesce_drip_noexcept() : true;
    cpu_out_pending = false;
    mtp_embed_pending = false;
    lot_slots_pending = {false, false};
    return main_err == cudaSuccess && miss_err == cudaSuccess && drip_ok;
}

void NemoChonkCuda::clear_pending_verify() noexcept {
    if (verify_pending.active && bank) {
        for (int mi = 0; mi < n_local_moe; ++mi) {
            try { bank->commit_verify_heat(mi, nullptr, 0, 0); } catch (...) {}
        }
    }
    pending_async_promotes.clear();
    verify_pending = VerifyPending{};
}

void NemoChonkCuda::fail() noexcept {
    valid = false;
    first_logits_ready = false;
    pf_session = PrefillSession{};
    pending_images.clear();
    active_images.clear();
    pc_drop_all();
    mtp.kv_pos = 0;
    mtp.has_prev_h = false;
    mtp.pending_toks.clear();
    pending_async_promotes.clear();
    clear_pending_verify();
    if (tp) {
        unusable = true;
        tp->shutdown();
    }
    if (!drain_streams()) unusable = true;
}

void NemoChonkCuda::synchronize_blocking(const char * what) {
    nemochonk_check(cudaGetLastError(), what);
    if (sync_ev) {
        nemochonk_check(cudaEventRecord(sync_ev.get(), s()), what);
        nemochonk_check(cudaEventSynchronize(sync_ev.get()), what);
    } else {
        nemochonk_check(cudaStreamSynchronize(s()), what);
    }
}

NemoChonkCuda::NemoChonkCuda(const GgufFile & g, NemoChonkConfig config, uint32_t ctx, LayerRange range,
                             std::shared_ptr<TpComm> comm, size_t expert_budget, size_t keep_free,
                             size_t * planned_experts, size_t shared_host_avail, bool enable_mtp,
                             bool prompt_cache)
    : cfg(std::move(config)), capacity(ctx), lo(int(range.lo)), hi(int(range.hi)),
      tp(std::move(comm)), chunk(int(std::min<uint32_t>(ctx, uint32_t(nemochonk_default_chunk(cfg.hidden))))),
      mtp_enabled(enable_mtp), prompt_cache_on(prompt_cache) {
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
    const size_t host_avail = shared_host_avail ? shared_host_avail : host_available_ram_bytes();

    cudaStream_t st = nullptr;
    nemochonk_check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "creating CUDA stream");
    stream.reset(st);
    cudaStream_t ms = nullptr;
    nemochonk_check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking), "creating miss CUDA stream");
    miss_stream.reset(ms);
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

    load_weights(g);
    allocate_state();
    const size_t planned_exp = setup_experts(g, expert_budget, std::max(keep_free, kNemoChonkMinDecodeReserve), host_avail);
    if (planned_experts) *planned_experts = planned_exp;
    synchronize();
}

NemoChonkCuda::~NemoChonkCuda() {
    const NemoChonkScopedDevice dev_guard(owner_dev);
    drain_streams();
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
    blas.reset();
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
    const Upload put = [this](const void * data, size_t bytes) { return upload(data, bytes); };
    size_t max_dq = 0;

    auto load_f32_vec = [&](const std::vector<float> & v) -> const float * {
        return static_cast<const float *>(upload(v.data(), v.size() * sizeof(float)));
    };
    auto load_role_vec = [&](int blk, NemoChonkRole role) -> const float * {
        return load_f32_vec(nemochonk_read_f32_tensor(g, nemochonk_tensor_name(cfg, blk, role)));
    };
    auto read_role_raw = [&](int blk, NemoChonkRole role, bool reorder_hh, int hh_block,
                             int & rows, int & cols, uint32_t & type, std::string & name) -> std::vector<char> {
        name = nemochonk_tensor_name(cfg, blk, role);
        const auto & t = g.tensors.at(name);
        auto raw = g.read(t);
        cols = int(t.ne[0]);
        rows = int(elements(t) / size_t(cols));
        type = t.type;
        if (reorder_hh && cfg.dialect == NemoChonkDialect::Maya) {
            if (raw.size() % size_t(rows) != 0)
                throw std::runtime_error("nemochonk: non-uniform row stride during Householder reorder on " + name);
            raw = nemochonk_reorder_householder_bytes(raw, raw.size() / size_t(rows),
                                                      cfg.gdp_n_head, cfg.gdp_r, hh_block);
        }
        return raw;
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
                          const std::string & name, bool is_lm_head) -> Mat {
        if (type == GGML_F32) {
            return {upload(raw.data(), raw.size()), GGML_F32, rows, cols, nullptr, nullptr};
        }
        const WeightFormat * fmt = weight_format(type);
        if (!fmt) throw std::runtime_error("nemochonk: unsupported CUDA weight format for " + name);
        // Load Q8_0 dense / LM-head matrices as compact Q8E (34 B/32 weights vs I8H 36 B/32) when cols % 64 == 0.
        if (type == GGML_Q8_0 && (cols % 64) == 0 && fmt->expert_format()) {
            fmt = fmt->expert_format();
        }
        Mat m = fmt->load(raw, rows, cols, put, s());
        if (!m.fmt || m.fmt->basis() != Basis::Plain)
            throw std::runtime_error("nemochonk: unsupported CUDA weight basis for " + name);
        // Rewrite eligible resident dense / LM-head matrices into 16x4 tiles (K6T/K5T/Q8ET/I8HT/...) for +15-20% decode BW.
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
            max_dq = std::max(max_dq, size_t(rows) * size_t(cols));
            bool dt = false;
            const int uid = m.fmt->u4h_id();
            const int pid = m.fmt->pair_matvec_id(dt);
            const bool can_gemm = m.fmt->has_gemm() && (cols % 64) == 0 &&
                                  ((uid >= 0 && uid != 3) || (dt && pid >= 0));
            if (!can_gemm) need_perm_dequant = true;
        }
        return m;
    };
    auto load_role_mat = [&](int blk, NemoChonkRole role, bool reorder_hh = false, int hh_block = 0,
                             bool is_lm_head = false) -> Mat {
        int rows = 0, cols = 0;
        uint32_t type = 0;
        std::string name;
        const auto raw = read_role_raw(blk, role, reorder_hh, hh_block, rows, cols, type, name);
        return upload_mat(raw, type, rows, cols, name, is_lm_head);
    };

    const int quant_fuse_max_rows = std::max({cfg.ff_dense_default, cfg.n_head * cfg.head_dim, cfg.ff_exp_default});
    auto can_fuse_type = [](uint32_t ty, int cols) {
        if (ty == GGML_BF16 || ty == GGML_F16 || ty == GGML_F32) return true;
        if (ty == GGML_Q8_0) return (cols % 32) == 0;
        if (ty == GGML_IQ4_NL) return (cols % 128) == 0;
        if (ty == GGML_Q6_K) return (cols % 256) == 0;
        return false;
    };
    struct FusedPart {
        NemoChonkRole role;
        bool reorder_hh = false;
        int hh_block = 0;
    };
    auto try_load_fused = [&](int blk, std::initializer_list<FusedPart> parts) -> Mat {
        uint32_t common_type = 0;
        int common_cols = 0, total_rows = 0;
        size_t total_bytes = 0;
        bool first = true;
        for (const auto & p : parts) {
            const auto & t = g.tensors.at(nemochonk_tensor_name(cfg, blk, p.role));
            const int cols = int(t.ne[0]);
            if (!can_fuse_type(t.type, cols)) return {};
            const int rows = int(elements(t) / size_t(cols));
            if (first) { common_type = t.type; common_cols = cols; first = false; }
            else if (t.type != common_type || cols != common_cols) return {};
            total_rows += rows;
            total_bytes += size_t(t.bytes);
        }
        // Keep quantized fused projections within the unfused dense row bound so dequant_half never grows.
        const bool is_quant = (common_type != GGML_BF16 && common_type != GGML_F16 && common_type != GGML_F32);
        if (is_quant && total_rows > quant_fuse_max_rows) return {};
        std::vector<char> combined;
        combined.reserve(total_bytes);
        for (const auto & p : parts) {
            int rows = 0, cols = 0;
            uint32_t type = 0;
            std::string name;
            const auto raw = read_role_raw(blk, p.role, p.reorder_hh, p.hh_block, rows, cols, type, name);
            combined.insert(combined.end(), raw.begin(), raw.end());
        }
        if (combined.size() != total_bytes)
            throw std::runtime_error("nemochonk: fused weight payload size mismatch");
        return upload_mat(combined, common_type, total_rows, common_cols, "fused", /*is_lm_head=*/false);
    };

    if (lo == 0 || (hi == cfg.n_layer && mtp_enabled)) {
        embedding.open(g, nemochonk_tensor_name(cfg, -1, NemoChonkRole::TokenEmbd));
    }
    if (hi == cfg.n_layer) {
        head = load_role_mat(-1, NemoChonkRole::Output, false, 0, /*is_lm_head=*/true);
        output_norm = load_role_vec(-1, NemoChonkRole::OutputNorm);
        hc_head_read = load_f32_vec(nemochonk_load_hc_read(g, cfg, -1, NemoChonkRole::HcHeadRead));
    }

    int gdp_count = 0, attn_count = 0, moe_count = 0;
    local.reserve(size_t(hi - lo));
    for (int blk = lo; blk < hi; ++blk) {
        const auto & lc = cfg.layers[size_t(blk)];
        auto & w = local.emplace_back();
        w.is_gdp = lc.is_gdp;
        w.has_dense_ffn = lc.has_dense_ffn;
        w.has_moe = lc.has_moe;

        w.attn_norm = load_role_vec(blk, NemoChonkRole::AttnNorm);
        w.hc_attn_read = load_f32_vec(nemochonk_load_hc_read(g, cfg, blk, NemoChonkRole::HcAttnRead));
        w.hc_attn_write = load_f32_vec(nemochonk_load_hc_write(g, cfg, blk, NemoChonkRole::HcAttnWrite));
        w.hc_attn_mix = load_f32_vec(nemochonk_load_hc_mix(g, cfg, blk, NemoChonkRole::HcAttnMix));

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
            w.ssm_a = load_f32_vec(nemochonk_load_ssm_a(g, cfg, blk));
            w.dt_bias = load_role_vec(blk, NemoChonkRole::SsmDtBias);
            w.conv_w = load_f32_vec(nemochonk_load_conv1d(g, cfg, blk));
            w.ssm_norm = load_role_vec(blk, NemoChonkRole::SsmNorm);
        } else {
            w.attn_idx = attn_count++;
            w.dsa_fused = try_load_fused(blk, {
                {NemoChonkRole::AttnQ, false, 0},
                {NemoChonkRole::AttnK, false, 0},
                {NemoChonkRole::AttnV, false, 0},
                {NemoChonkRole::IdxAttnK, false, 0},
                {NemoChonkRole::IdxProj, false, 0},
            });
            if (!w.dsa_fused.p) {
                w.wq = load_role_mat(blk, NemoChonkRole::AttnQ);
                w.wk = load_role_mat(blk, NemoChonkRole::AttnK);
                w.wv = load_role_mat(blk, NemoChonkRole::AttnV);
                w.idx_wk = load_role_mat(blk, NemoChonkRole::IdxAttnK);
                w.idx_proj = load_role_mat(blk, NemoChonkRole::IdxProj);
            }
            w.wo = load_role_mat(blk, NemoChonkRole::AttnOut);
            w.idx_q_norm_w = load_role_vec(blk, NemoChonkRole::IdxQNormW);
            w.idx_q_norm_b = load_role_vec(blk, NemoChonkRole::IdxQNormB);
            w.idx_k_norm_w = load_role_vec(blk, NemoChonkRole::IdxKNormW);
            w.idx_k_norm_b = load_role_vec(blk, NemoChonkRole::IdxKNormB);
            w.idx_wqb = load_role_mat(blk, NemoChonkRole::IdxAttnQB);
        }

        if (lc.has_dense_ffn || lc.has_moe) {
            w.ffn_norm = load_role_vec(blk, NemoChonkRole::FfnNorm);
            w.hc_ffn_read = load_f32_vec(nemochonk_load_hc_read(g, cfg, blk, NemoChonkRole::HcFfnRead));
            w.hc_ffn_write = load_f32_vec(nemochonk_load_hc_write(g, cfg, blk, NemoChonkRole::HcFfnWrite));
            w.hc_ffn_mix = load_f32_vec(nemochonk_load_hc_mix(g, cfg, blk, NemoChonkRole::HcFfnMix));
            if (lc.has_dense_ffn) {
                w.ffn_up = load_role_mat(blk, NemoChonkRole::FfnUp);
                w.ffn_down = load_role_mat(blk, NemoChonkRole::FfnDown);
            } else {
                w.moe_idx = moe_count++;
                w.hc_moe_read = load_f32_vec(nemochonk_load_hc_read(g, cfg, blk, NemoChonkRole::HcMoeRead));
                w.ffn_pre_exp_norm = load_role_vec(blk, NemoChonkRole::FfnPreExpNorm);
                w.moe_pre_fused = try_load_fused(blk, {
                    {NemoChonkRole::FfnGateInp, false, 0},
                    {NemoChonkRole::FfnLatentDown, false, 0},
                });
                if (!w.moe_pre_fused.p) {
                    w.router = load_role_mat(blk, NemoChonkRole::FfnGateInp);
                    w.latent_down = load_role_mat(blk, NemoChonkRole::FfnLatentDown);
                }
                w.router_bias = load_role_vec(blk, NemoChonkRole::ExpProbsBias);
                w.latent_up = load_role_mat(blk, NemoChonkRole::FfnLatentUp);
                w.routed_norm = load_role_vec(blk, NemoChonkRole::FfnRoutedNorm);
                if (cfg.n_expert_shared > 0) {
                    w.shared_up = load_role_mat(blk, NemoChonkRole::FfnUpShexp);
                    w.shared_down = load_role_mat(blk, NemoChonkRole::FfnDownShexp);
                }
            }
        }
    }

    if (hi == cfg.n_layer && mtp_enabled) {
        auto load_mtp_vec = [&](NemoChonkRole role) -> const float * {
            return load_f32_vec(nemochonk_read_f32_tensor(g, nemochonk_mtp_tensor_name(cfg, role)));
        };
        auto load_mtp_mat = [&](NemoChonkRole role) -> Mat {
            const std::string name = nemochonk_mtp_tensor_name(cfg, role);
            const auto & t = g.tensors.at(name);
            const auto raw = g.read(t);
            const int cols = int(t.ne[0]);
            const int rows = int(elements(t) / size_t(cols));
            return upload_mat(raw, t.type, rows, cols, name, /*is_lm_head=*/false);
        };
        auto try_load_mtp_fused = [&](std::initializer_list<NemoChonkRole> roles) -> Mat {
            uint32_t common_type = 0;
            int common_cols = 0, total_rows = 0;
            size_t total_bytes = 0;
            bool first = true;
            for (NemoChonkRole r : roles) {
                const auto & t = g.tensors.at(nemochonk_mtp_tensor_name(cfg, r));
                const int cols = int(t.ne[0]);
                if (!can_fuse_type(t.type, cols)) return {};
                const int rows = int(elements(t) / size_t(cols));
                if (first) { common_type = t.type; common_cols = cols; first = false; }
                else if (t.type != common_type || cols != common_cols) return {};
                total_rows += rows;
                total_bytes += size_t(t.bytes);
            }
            const bool is_quant = (common_type != GGML_BF16 && common_type != GGML_F16 && common_type != GGML_F32);
            if (is_quant && total_rows > quant_fuse_max_rows) return {};
            std::vector<char> combined;
            combined.reserve(total_bytes);
            for (NemoChonkRole r : roles) {
                const auto & t = g.tensors.at(nemochonk_mtp_tensor_name(cfg, r));
                const auto raw = g.read(t);
                combined.insert(combined.end(), raw.begin(), raw.end());
            }
            if (combined.size() != total_bytes)
                throw std::runtime_error("nemochonk: fused MTP weight payload size mismatch");
            return upload_mat(combined, common_type, total_rows, common_cols, "mtp_fused", /*is_lm_head=*/false);
        };
        mtp.loaded = true;
        mtp.enorm = load_mtp_vec(NemoChonkRole::MtpEnorm);
        mtp.hnorm = load_mtp_vec(NemoChonkRole::MtpHnorm);
        mtp.eh_proj = load_mtp_mat(NemoChonkRole::MtpEhProj);
        mtp.final_norm = load_mtp_vec(NemoChonkRole::MtpFinalNorm);

        auto & mw = mtp.layer;
        mw.is_gdp = false;
        mw.has_dense_ffn = false;
        mw.has_moe = true;
        mw.attn_idx = attn_count++;
        mw.moe_idx = moe_count++;
        mw.attn_norm = load_mtp_vec(NemoChonkRole::AttnNorm);
        mw.dsa_fused = try_load_mtp_fused({
            NemoChonkRole::AttnQ, NemoChonkRole::AttnK, NemoChonkRole::AttnV,
            NemoChonkRole::IdxAttnK, NemoChonkRole::IdxProj,
        });
        if (!mw.dsa_fused.p) {
            mw.wq = load_mtp_mat(NemoChonkRole::AttnQ);
            mw.wk = load_mtp_mat(NemoChonkRole::AttnK);
            mw.wv = load_mtp_mat(NemoChonkRole::AttnV);
            mw.idx_wk = load_mtp_mat(NemoChonkRole::IdxAttnK);
            mw.idx_proj = load_mtp_mat(NemoChonkRole::IdxProj);
        }
        mw.wo = load_mtp_mat(NemoChonkRole::AttnOut);
        mw.idx_q_norm_w = load_mtp_vec(NemoChonkRole::IdxQNormW);
        mw.idx_q_norm_b = load_mtp_vec(NemoChonkRole::IdxQNormB);
        mw.idx_k_norm_w = load_mtp_vec(NemoChonkRole::IdxKNormW);
        mw.idx_k_norm_b = load_mtp_vec(NemoChonkRole::IdxKNormB);
        mw.idx_wqb = load_mtp_mat(NemoChonkRole::IdxAttnQB);

        mw.ffn_norm = load_mtp_vec(NemoChonkRole::FfnNorm);
        if (g.tensors.count(nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnPreExpNorm)) > 0) {
            mw.ffn_pre_exp_norm = load_mtp_vec(NemoChonkRole::FfnPreExpNorm);
        }
        mw.moe_pre_fused = try_load_mtp_fused({NemoChonkRole::FfnGateInp, NemoChonkRole::FfnLatentDown});
        if (!mw.moe_pre_fused.p) {
            mw.router = load_mtp_mat(NemoChonkRole::FfnGateInp);
            mw.latent_down = load_mtp_mat(NemoChonkRole::FfnLatentDown);
        }
        mw.router_bias = load_mtp_vec(NemoChonkRole::ExpProbsBias);
        mw.latent_up = load_mtp_mat(NemoChonkRole::FfnLatentUp);
        mw.routed_norm = load_mtp_vec(NemoChonkRole::FfnRoutedNorm);
        if (cfg.n_expert_shared > 0) {
            mw.shared_up = load_mtp_mat(NemoChonkRole::FfnUpShexp);
            mw.shared_down = load_mtp_mat(NemoChonkRole::FfnDownShexp);
        }
    }

    n_local_moe = moe_count;
    gdp_states.resize(size_t(gdp_count));
    attn_caches.resize(size_t(attn_count));
    dequant_half_max_elems = max_dq;
    dequant_half_elems = need_perm_dequant ? max_dq : 0u;
}

void NemoChonkCuda::allocate_state() {
    const size_t C = size_t(chunk);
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
    // On VMM-capable GPUs with capacity > 64K, reserve full contiguous VA and map 64K initially so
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
        kv_bytes_total += dsa_kv.mapped_bytes() + dsa_ik_kv.mapped_bytes();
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
    const bool any_dsa_fused = std::any_of(local.begin(), local.end(), [](const NemoChonkLayer & l) { return l.dsa_fused.p != nullptr; }) ||
                               (mtp.loaded && mtp.layer.dsa_fused.p != nullptr);
    const bool any_moe_fused = std::any_of(local.begin(), local.end(), [](const NemoChonkLayer & l) { return l.moe_pre_fused.p != nullptr; }) ||
                               (mtp.loaded && mtp.layer.moe_pre_fused.p != nullptr);
    const bool need_ffn_hid = any_dense || (n_local_moe > 0 && cfg.n_expert_shared > 0);
    const size_t F_hid = any_dense && (n_local_moe > 0 && cfg.n_expert_shared > 0) ? F_max
                       : any_dense ? F_dense
                       : F_exp;

    streams_buf = alloc<float>(C * S * H);
    x_buf = alloc<float>(C * H);
    y_buf = alloc<float>(C * H);
    if (n_local_moe > 0) {
        shortcut_buf = alloc<float>(C * H);
        if (cfg.n_expert_shared > 0) shared_buf = alloc<float>(C * H);
        routed_out_buf = alloc<float>(C * H);
        lat_buf = alloc<float>(C * L);
        routed_norm_buf = alloc<float>(C * L);
        route_logits = alloc<float>(C * E);
        route_weights = alloc<float>(C * K);
        expert_ids = alloc<int>(C * K);
        decode_asg_ids = alloc<int>(C * K);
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
    size_t gdp_mix_b = 0, dsa_mix_b = 0;
    if (!gdp_states.empty()) {
        const size_t qd = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk);
        const size_t kd = size_t(cfg.gdp_r) * qd;
        const size_t vd = size_t(cfg.gdp_r) * size_t(cfg.gdp_inner);
        gdp_mix_b = align256(C * qd * 4u) * 2u + align256(C * kd * 4u) * 2u + align256(C * vd * 4u) * 2u +
                    align256(C * size_t(cfg.gdp_inner) * 4u) * 2u + align256(C * size_t(cfg.gdp_n_head) * 4u) +
                    align256(C * size_t(cfg.gdp_r) * size_t(cfg.gdp_n_head) * 4u);
        if (any_gdp_fused) {
            const size_t gdp_v_w = vd + size_t(cfg.gdp_inner) + size_t(cfg.gdp_n_head) + size_t(cfg.gdp_r) * size_t(cfg.gdp_n_head);
            const size_t gdp_full_w = qd + kd + gdp_v_w;
            const size_t need_el = any_gdp_full_fused
                ? (C * gdp_full_w)
                : std::max(gdp_full_w, C * std::max(qd + kd, gdp_v_w));
            layer_scratch_b = std::max(layer_scratch_b, need_el * sizeof(float));
        }
    }
    if (!attn_caches.empty()) {
        const size_t qd = size_t(cfg.n_head) * size_t(cfg.head_dim);
        const size_t hd = size_t(cfg.head_dim), id = size_t(cfg.idx_head_dim), ih = size_t(cfg.idx_n_head);
        dsa_mix_b = align256(C * qd * 4u) * 2u + align256(C * hd * 4u) * 2u + align256(C * H * 4u) +
                    align256(C * id * 4u) * 2u + align256(C * ih * id * 4u) + align256(C * ih * 4u) +
                    align256(C * size_t(cfg.idx_top_k) * sizeof(int));
        if (any_dsa_fused) layer_scratch_b = std::max(layer_scratch_b, C * (qd + 2u * hd + id + ih) * sizeof(float));
        const size_t idx_rows = size_t(std::min(chunk, kNemoChonkIdxChunk));
        if (capacity > 16384u) {
            dsa_topk_scratch = alloc<uint32_t>(idx_rows * size_t(nemochonk_cuda::kDsaTopkScratchStride));
        }
        if ((cfg.n_head % 16) == 0 && cfg.head_dim == 256) {
            dsa_mqa_split_scratch = alloc<float>(size_t(nemochonk_cuda::kDsaMqaMaxSplitTokens) *
                                                 size_t(nemochonk_cuda::kDsaMqaMaxSplits) * size_t(cfg.n_head) *
                                                 size_t(nemochonk_cuda::kDsaMqaSplitStride));
        }
    }
    char * mixer_base = static_cast<char *>(allocate(std::max(gdp_mix_b, dsa_mix_b)));
    if (!gdp_states.empty()) {
        const size_t qd = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk);
        const size_t kd = size_t(cfg.gdp_r) * qd, vd = size_t(cfg.gdp_r) * size_t(cfg.gdp_inner);
        size_t off = 0;
        auto take_f = [&](size_t n) { auto * p = reinterpret_cast<float *>(mixer_base + off); off += align256(n * 4u); return p; };
        gdp_q_raw = take_f(C * qd); gdp_k_raw = take_f(C * kd); gdp_v_raw = take_f(C * vd);
        gdp_q_act = take_f(C * qd); gdp_k_act = take_f(C * kd); gdp_v_act = take_f(C * vd);
        gdp_gate = take_f(C * size_t(cfg.gdp_inner)); gdp_alpha = take_f(C * size_t(cfg.gdp_n_head));
        gdp_beta = take_f(C * size_t(cfg.gdp_r) * size_t(cfg.gdp_n_head)); gdp_out = take_f(C * size_t(cfg.gdp_inner));
    }
    if (!attn_caches.empty()) {
        const size_t qd = size_t(cfg.n_head) * size_t(cfg.head_dim);
        const size_t hd = size_t(cfg.head_dim), id = size_t(cfg.idx_head_dim), ih = size_t(cfg.idx_n_head);
        size_t off = 0;
        auto take_f = [&](size_t n) { auto * p = reinterpret_cast<float *>(mixer_base + off); off += align256(n * 4u); return p; };
        dsa_q = take_f(C * qd); dsa_k = take_f(C * hd); dsa_v = take_f(C * hd); dsa_out = take_f(C * qd);
        dsa_x_ln = take_f(C * H); dsa_ik_raw = take_f(C * id); dsa_ik = take_f(C * id);
        dsa_iq = take_f(C * ih * id); dsa_iw = take_f(C * ih);
        dsa_topk_ids = reinterpret_cast<int *>(mixer_base + off);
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
    if (dequant_half_elems > 0) dequant_half = alloc<__half>(dequant_half_elems);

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
}

void NemoChonkCuda::reset_recurrent_state() {
    const size_t conv_bytes = size_t(cfg.gdp_conv_channels()) * size_t(cfg.gdp_conv_k - 1) * sizeof(float);
    const size_t s_bytes = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk) * size_t(cfg.gdp_dv) * sizeof(float);
    for (auto & gs : gdp_states) {
        nemochonk_check(cudaMemsetAsync(gs.conv, 0, conv_bytes, s()), "clearing GDP conv state");
        nemochonk_check(cudaMemsetAsync(gs.s, 0, s_bytes, s()), "clearing GDP recurrent state");
    }
}

void NemoChonkCuda::ensure_verify_snapshots() {
    if (gdp_states.empty() || verify_snapshots_ready) return;
    const size_t conv_elems = size_t(cfg.gdp_conv_channels()) * size_t(cfg.gdp_conv_k - 1);
    const size_t s_elems = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk) * size_t(cfg.gdp_dv);
    const size_t V = size_t(kNemoChonkVerifyMax);
    const size_t qd = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk);
    const size_t kd = size_t(cfg.gdp_r) * qd;
    const size_t vd = size_t(cfg.gdp_r) * size_t(cfg.gdp_inner);

    // Transactional allocation: on any OOM, staging frees cleanly and verify_snapshots_ready stays false.
    std::vector<NemoChonkAlloc> staged;
    staged.reserve(gdp_states.size() * 7u);
    auto tmp_alloc = [&](size_t count) -> float * {
        void * ptr = nullptr;
        nemochonk_check(cudaMalloc(&ptr, count * sizeof(float)), "allocating GDP verify snapshot");
        staged.emplace_back(ptr);
        return static_cast<float *>(ptr);
    };
    struct SnapPtrs { float *sc, *ss, *vq, *vk, *vv, *va, *vb; };
    std::vector<SnapPtrs> ptrs;
    ptrs.reserve(gdp_states.size());
    for (size_t i = 0; i < gdp_states.size(); ++i) {
        ptrs.push_back({
            tmp_alloc(conv_elems), tmp_alloc(s_elems),
            tmp_alloc(V * qd), tmp_alloc(V * kd), tmp_alloc(V * vd),
            tmp_alloc(V * size_t(cfg.gdp_n_head)),
            tmp_alloc(V * size_t(cfg.gdp_r) * size_t(cfg.gdp_n_head)),
        });
    }
    for (size_t i = 0; i < gdp_states.size(); ++i) {
        auto & gs = gdp_states[i];
        gs.snap_conv = ptrs[i].sc; gs.snap_s = ptrs[i].ss; gs.ver_q_raw = ptrs[i].vq;
        gs.ver_k_raw = ptrs[i].vk; gs.ver_v_raw = ptrs[i].vv; gs.ver_alpha = ptrs[i].va; gs.ver_beta = ptrs[i].vb;
    }
    for (auto & a : staged) memory.push_back(std::move(a));
    verify_snapshots_ready = true;
}

void NemoChonkCuda::ensure_indexer_scores(int n, int seq_len) {
    const size_t need = size_t(n) * size_t(seq_len);
    if (need <= dsa_idx_scores_cap) return;
    const size_t max_idx_rows = size_t(std::min(chunk, kNemoChonkIdxChunk));
    const size_t rows = (n == 1) ? 1u : std::max(size_t(n), max_idx_rows);
    const bool lazy_kv = dsa_kv.lazy() || dsa_ik_kv.lazy();
    const uint64_t target_seq = (lazy_kv && seq_len <= kNemoChonkLazyKvInitRows)
                                    ? std::min<uint64_t>(capacity, uint64_t(kNemoChonkLazyKvInitRows))
                                    : std::min<uint64_t>(capacity, uint64_t(seq_len) * 2u);
    const size_t alloc_n = std::max(need, rows * size_t(target_seq));
    if (dsa_idx_scores_mem) {
        synchronize();
        dsa_idx_scores_mem.reset(); dsa_idx_scores = nullptr; dsa_idx_scores_cap = 0;
    }
    const size_t need_b = alloc_n * sizeof(float);
    // Guard against OOM without shrinking banks on transient prefill borrows when plenty of VRAM remains.
    const size_t keep = std::min(std::max(bank_keep_free, kNemoChonkMinDecodeReserve), size_t(128) << 20);
    if (bank && lazy_kv && device_free_bytes() < need_b + keep) {
        synchronize();
        const size_t fr = device_free_bytes();
        if (fr < need_b + keep && bank->shrink_to_free((need_b + keep) - fr, std::max(cfg.n_expert_used, kv_bank_floor_slots), true) > 0)
            std::fill(moe_full_gen.begin(), moe_full_gen.end(), 0u);
    }
    void * ptr = nullptr;
    nemochonk_check(cudaMalloc(&ptr, need_b), "allocating DSA indexer scores");
    dsa_idx_scores_mem.reset(ptr); dsa_idx_scores = static_cast<float *>(ptr); dsa_idx_scores_cap = alloc_n;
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
        std::string name;
        uint32_t type = 0;
        const WeightFormat * wf = nullptr;
        int rows = 0, cols = 0;
        size_t stride = 0, aux_stride = 0, dst_off = 0;
        bool down_col_major = false;
    };

    std::vector<size_t> slot_bytes(size_t(n_local_moe), 0);
    moe_res_first_eligible.assign(size_t(n_local_moe), 0);
    auto projs = std::make_shared<std::vector<std::array<ExpertProj, 3>>>(size_t(n_local_moe));
    std::map<std::string, const MappedGguf *> shard;
    std::map<std::string, std::shared_ptr<os::ReadFile>> shard_raw;
    std::vector<std::tuple<const WeightFormat *, int, int>> warmed;
    bool tier_ok = true;
    bool any_float_experts = false;
    bool any_make_slice = false;

    auto setup_one_moe = [&](NemoChonkLayer & lw, const std::string & up_name, const std::string & dn_name) {
        const int mi = lw.moe_idx;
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
            const auto wkey = std::make_tuple(wf, rows, cols);
            if (std::find(warmed.begin(), warmed.end(), wkey) == warmed.end()) {
                wf->warm_expert_bank(rows, cols);
                warmed.push_back(wkey);
            }
            const MappedGguf * mapping = nullptr;
            std::shared_ptr<os::ReadFile> raw_file;
            std::function<std::vector<char>(uint64_t)> make_slice;
            if (t.make_slice) {
                make_slice = t.make_slice;
                any_make_slice = true;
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
                mapping, std::move(raw_file), std::move(make_slice), tname, t.type, wf, rows, cols, st, ax, dst_off};
            slot_bytes[size_t(mi)] += st + ax;
        };

        // p = 0 (gate) intentionally empty for 2-matrix NemoChonk MoE; p = 1 (up), p = 2 (down).
        bind_proj(1, up_name, tu, wfu, stu, axu);
        bind_proj(2, dn_name, td, wfd, std_, axd);
        const WeightFormat * rfu = wfu ? wfu->runtime_expert_format() : nullptr;
        const WeightFormat * rfd = wfd ? wfd->runtime_expert_format() : nullptr;
        moe_res_first_eligible[size_t(mi)] =
            (rfu && rfd &&
             (tu.type == GGML_MXFP4 || rfu->expert_kernel_id() >= 0) &&
             (td.type == GGML_MXFP4 || rfd->expert_kernel_id() >= 0)) ? 1 : 0;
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
    for (int blk = 0; blk < cfg.n_layer; ++blk) {
        if (!cfg.layers[size_t(blk)].has_moe) continue;
        const auto itu = g.tensors.find(nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnUpExps));
        const auto itd = g.tensors.find(nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnDownExps));
        if (itu == g.tensors.end() || itd == g.tensors.end()) continue;
        if (itu->second.type == GGML_F32 && itd->second.type == GGML_F32) continue;
        const WeightFormat * wfu = nullptr;
        const WeightFormat * wfd = nullptr;
        size_t stu = 0, axu = 0, std_ = 0, axd = 0;
        if (expert_proj_layout(itu->second, wfu, stu, axu) && expert_proj_layout(itd->second, wfd, std_, axd)) {
            model_all_experts_b += (stu + axu + std_ + axd) * size_t(cfg.n_expert);
        }
    }

    if (mtp_enabled && cfg.has_mtp) {
        const auto itu = g.tensors.find(nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnUpExps));
        const auto itd = g.tensors.find(nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnDownExps));
        if (itu != g.tensors.end() && itd != g.tensors.end() && !(itu->second.type == GGML_F32 && itd->second.type == GGML_F32)) {
            const WeightFormat * wfu = nullptr;
            const WeightFormat * wfd = nullptr;
            size_t stu = 0, axu = 0, std_ = 0, axd = 0;
            if (expert_proj_layout(itu->second, wfu, stu, axu) && expert_proj_layout(itd->second, wfd, std_, axd)) {
                model_all_experts_b += (stu + axu + std_ + axd) * size_t(cfg.n_expert);
            }
        }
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
    // so lazy bank growth and fit_host_tier() never push free VRAM below keep_free.
    const size_t free_vram = device_free_bytes();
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
    const bool direct_io_ok = host_tier_os_direct_io_supported() && !any_make_slice;
    const bool model_exceeds_ram =
        host_ram_bytes() > 0 && std::max(model_all_experts_b, model_total_b) > host_ram_bytes();
    HostTierPlan ht_plan{};
    size_t cpu_lane_dev_vram = 0;
    size_t transient_scratch_vram = 0;
    size_t down_trans_vram = 0;
    int transient_slots = 0;
    cpu_pf_max_asg = nemochonk_cpu_pf_max_asg(chunk, cfg.n_expert_used, kNemoChonkCpuSmallMax);
    // Reserve 16 MiB post-plan CUDA allocator/stream slack so bank/CPU-lane/scratch allocations below
    // never push device_free_bytes() - planned_exp below keep_free and trigger false --fit retries.
    constexpr size_t kPostPlanVramSlack = size_t(16) << 20;
    const size_t min_bank = slot_total * size_t(cfg.n_expert_used);
    const int cpu_threads = HostTierCpuExec::default_threads();
    bool want_col_down = false;
    if (cpu_threads > 0) {
        for (int mi = 0; mi < n_local_moe; ++mi) {
            const auto & pr = (*projs)[size_t(mi)][2];
            if (pr.type == GGML_MXFP4 && pr.aux_stride > 0 && (pr.rows & 31) == 0 && (pr.cols & 31) == 0) {
                want_col_down = true;
                break;
            }
        }
    }
    if (!coherent && tier_ok && likely_partial && slot_total >= (size_t(1) << 20) && max_slot_b > 0) {
        const size_t min_bytes = min_total_blocks * max_slot_b;
        double rank_tier_w = 0.0, total_tier_w = 0.0;
        host_tier_deficit_weights(total_all_experts_b, model_all_experts_b, avail_for_bank_full, local_ranks,
                                  rank_tier_w, total_tier_w);
        // On multi-GPU single-node NVMe-spill splits (e.g. Flash 422B), pre-weight HostTier RAM by actual
        // non-VRAM expert deficit + early-layer routing entropy (trunk layers in first half ~1.18x, MTP ~0.58x
        // due to 3.5x VRAM spread) so ranks start at miss-balanced equilibrium without a T1->T3 rebalance dip.
        if (local_ranks > 1 && local_ranks == world_ranks && model_exceeds_ram && cfg.n_layer > 0) {
            const int mid_layer = cfg.n_layer / 2;
            double my_w = 0.0, all_w = 0.0;
            for (int blk = 0; blk < cfg.n_layer; ++blk) {
                if (!cfg.layers[size_t(blk)].has_moe) continue;
                const double lw = (blk < mid_layer) ? 1.18 : 1.00;
                all_w += lw;
                if (blk >= lo && blk < hi) my_w += lw;
            }
            if (mtp_enabled && cfg.has_mtp) {
                const double mw = 0.58;
                all_w += mw;
                if (mtp.loaded) my_w += mw;
            }
            if (my_w > 0.0 && all_w > my_w) {
                rank_tier_w = my_w;
                total_tier_w = all_w;
            }
        }
        // Leave ~8 GiB host-OS headroom when model exceeds RAM (e.g. Flash 422B on 128 GiB) so embeddings,
        // page tables, and client processes stay out of swap; chunk-tail packing recovers ~1.95 GiB back.
        const size_t max_host_reserve = model_exceeds_ram ? (size_t(8) << 30) : (size_t(5) << 30);
        const size_t min_host_reserve = model_exceeds_ram
                                            ? std::clamp(host_ram_bytes() / 16u, size_t(4) << 30, max_host_reserve)
                                            : (size_t(4) << 30);
#if defined(__linux__)
        constexpr size_t kPtBytesPerGib = size_t(2) << 20;  // 2 MiB THP + cudaHostRegister (~1.94 MiB/GiB)
#else
        constexpr size_t kPtBytesPerGib = size_t(4) << 20;
#endif
        ht_plan = plan_host_tier(host_avail, host_ram_bytes(), total_all_experts_b, model_all_experts_b,
                                 local_ranks, world_ranks, min_bytes, tier_chunk_b,
                                 min_host_reserve, max_host_reserve, kPtBytesPerGib,
                                 ht_env, is_wsl(), rank_tier_w, total_tier_w, 0,
                                 direct_io_ok, model_exceeds_ram);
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
            if (want_col_down && transient_slots >= 2) {
                // Sparse col-major decode uses 0 transient scratch slots; borrow them transiently during super-window
                // prefill (unioned with temp_dequant) so +178.5 MiB/GPU goes to permanent VRAM expert banks.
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
            (ht_plan.want_bytes > 0
                 ? tqllm::host_tier_partial_ram(ht_plan.want_bytes, total_all_experts_b, floor_budget)
                 : (model_all_experts_b > host_avail));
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
    // Charge lazy/unallocated VRAM in planned_exp, guaranteeing full-context fit even when lazy KV grows to capacity.
    size_t planned_exp = std::max(plan.bytes, floor_plan.bytes + lazy_kv_unmapped_b) + padding;
    host_tier_vram_bank_b = floor_plan.bytes;
    const int max_slots = *std::max_element(plan.slots.begin(), plan.slots.end());

    bool any_partial = false;
    size_t max_layer_bank_b = 0;
    for (size_t mi = 0; mi < slot_bytes.size(); ++mi) {
        if (slot_bytes[mi] && (plan.slots[mi] < cfg.n_expert || floor_plan.slots[mi] < cfg.n_expert)) any_partial = true;
        max_layer_bank_b = std::max(max_layer_bank_b, slot_bytes[mi] * size_t(plan.slots[mi]));
    }

    const MixedExpertCache::Source source = [projs](int mi, int expert) {
        std::array<ExpertPayload, 3> out{};
        out[0] = {0, {nullptr, 0}, {}};  // empty gate for 2-matrix MoE
        for (int p = 1; p < 3; ++p) {
            const auto & src = (*projs)[size_t(mi)][size_t(p)];
            if (src.make_slice) {
                auto buf = std::make_shared<std::vector<char>>(src.make_slice(uint64_t(expert)));
                out[size_t(p)] = {src.type, {buf->data(), buf->size()}, std::move(buf)};
            } else {
                out[size_t(p)] = {src.type, src.map->expert(src.name, uint64_t(expert)), {}};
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

    // Optional elastic pinned HostExpertTier + HostTierCpuExec when VRAM holds a partial expert set
    bool use_deficit_class_weights = false;
    if (tier_ok && ht_plan.elastic_chunks > 0) {
        const auto weighted_per_chunk = HostExpertTier::class_blocks_for(
            slot_bytes, ht_plan.chunk_bytes, cfg.n_expert, plan.slots);
        bool ok = true;
        for (size_t mi = 0; mi < slot_bytes.size(); ++mi) {
            if (slot_bytes[mi] && weighted_per_chunk[mi] <= 0) { ok = false; break; }
        }
        if (ok) {
            const size_t weighted_tot = size_t(HostExpertTier::blocks_for(
                slot_bytes, ht_plan.chunk_bytes, cfg.n_expert, plan.slots));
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
                use_deficit_class_weights ? plan.slots : std::vector<int>{}));
            size_t total_rank_blocks = 0;
            for (size_t sb : slot_bytes) {
                if (sb) total_rank_blocks += size_t(cfg.n_expert);
            }
            const int rank_full_chunks = int((total_rank_blocks + size_t(blk_per_chunk) - 1u) / size_t(blk_per_chunk));
            const int grown = std::min(rank_full_chunks, (ht_plan.elastic_chunks * 3) / 2);
            tier_meta_chunks = std::max(ht_plan.elastic_chunks, grown);
        }

        const bool use_col_down = want_col_down && cpu_threads > 0;
        bool use_6part = use_col_down && direct_io_ok;
        bool use_14part = use_6part;
        if (use_col_down) {
            for (int mi = 0; mi < n_local_moe; ++mi) {
                if (!slot_bytes[size_t(mi)]) continue;
                const auto & pr_u = (*projs)[size_t(mi)][1];
                auto & pr_d = (*projs)[size_t(mi)][2];
                if (pr_d.type == GGML_MXFP4 && pr_d.aux_stride > 0 && (pr_d.rows & 31) == 0 && (pr_d.cols & 31) == 0) {
                    pr_d.down_col_major = true;
                }
                if (!(pr_u.type == GGML_MXFP4 && pr_u.aux_stride > 0 && (pr_u.rows % 64) == 0 && (pr_u.cols % 32) == 0 &&
                      pr_d.down_col_major && (pr_d.rows % 128) == 0 && (pr_d.cols % 32) == 0 &&
                      !pr_u.make_slice && !pr_d.make_slice)) {
                    use_6part = false;
                    use_14part = false;
                } else if ((pr_u.rows % 8) != 0 || ((size_t(pr_u.rows / 8) * size_t(pr_u.cols >> 1)) & 31u) != 0 ||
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
        const int max_readers = use_14part ? 12 : (use_6part ? 10 : (direct_io_ok ? 6 : 8));
        const int readers = multi_part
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
            use_deficit_class_weights ? plan.slots : std::vector<int>{});
        host_tier_chunk_registered.assign(size_t(tier_meta_chunks), 0u);
        host_tier->set_part_loader(n_parts, std::move(load_part_fn));
        if (use_col_down && multi_part) {
            host_tier->set_raw_part_loader([load_part_impl](int mi, int expert, int part_idx, char * dst) {
                load_part_impl(mi, expert, part_idx, dst, /*allow_col_major=*/false);
            });
        }
        if (transient_scratch_vram > 0 && transient_slots >= 2 && max_slot_b > 0) {
            try {
                (void)bank->init_transient_scratch(transient_slots, max_slot_b);
            } catch (...) {
                (void)cudaGetLastError();  // optional acceleration: degrade cleanly to 0 transient slots on OOM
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
            const auto & pr = (*projs)[size_t(mi)];
            HostTierCpuLayerDesc d{};
            d.gate_type = 0;
            d.up_type = pr[1].type;
            d.down_type = pr[2].type;
            d.piece[0] = 0;
            d.piece[1] = 0;
            d.piece[2] = pr[1].stride;
            d.piece[3] = pr[1].aux_stride;
            d.piece[4] = pr[2].stride;
            d.piece[5] = pr[2].aux_stride;
            d.activation = HostTierMoeAct::ClampedReluSqr;
            d.relu_clamp = cfg.relu_clamp;
            d.down_col_major = pr[2].down_col_major;
            if (HostTierCpuExec::supports_layer(d, cfg.moe_latent_dim, cfg.ff_exp_default)) {
                moe_cpu_desc[size_t(mi)] = d;
                moe_cpu_eligible[size_t(mi)] = 1;
                ++n_cpu;
            }
        }
        if (n_cpu > 0 && cpu_pf_max_asg > 0) {
            const size_t small_tok = size_t(std::min(chunk, kNemoChonkCpuSmallMax));
            const size_t L = size_t(cfg.moe_latent_dim);
            pinned_cpu_x = alloc_host<__half>(size_t(chunk) * L);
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

void NemoChonkCuda::calibrate_cpu_lane_once() {
    if (cpu_lane_calibrated || (!cpu_exec && !host_tier)) return;
    cpu_lane_calibrated = true;
    const NemoChonkScopedDevice dev_guard(owner_dev);

    // 1) Measure actual pinned-host -> device PCIe H2D link speed (~15 ms on discrete GPUs).
    cudaStream_t ps = bank_miss_stream ? bank_miss_stream : (miss_stream ? miss_stream.get() : s());
    pcie_h2d_gbps = measure_pcie_h2d_gbps(ps);

    if (!cpu_exec) return;

    struct CalParkGuard {
        HostTierCpuExec * exec;
        ~CalParkGuard() noexcept {
            if (exec) exec->park();
        }
    } park_guard{cpu_exec.get()};

    // 2) Measure sustained host DDR streaming read bandwidth (~5 ms).
    host_ddr_gbps = cpu_exec->measure_ddr_gbps();

    // 3) Cold-RAM per-class CPU kernel calibration (~10 ms/class).
    using CalKey = std::tuple<uint32_t, uint32_t, uint32_t, uint8_t, uint32_t,
                              size_t, size_t, size_t, size_t, size_t, size_t>;
    std::map<CalKey, HostTierCpuTiming> cal_cache;
    double cpu_bw_sum = 0.0;
    int cpu_bw_n = 0;
    int eligible_n = 0;
    for (int mi = 0; mi < n_local_moe; ++mi) {
        if (size_t(mi) >= moe_cpu_eligible.size() || !moe_cpu_eligible[size_t(mi)]) continue;
        ++eligible_n;
        const auto & d = moe_cpu_desc[size_t(mi)];
        uint32_t clamp_bits = 0;
        std::memcpy(&clamp_bits, &d.relu_clamp, sizeof(clamp_bits));
        const CalKey key{d.gate_type, d.up_type, d.down_type, uint8_t(d.activation), clamp_bits,
                         d.piece[0], d.piece[1], d.piece[2], d.piece[3], d.piece[4], d.piece[5]};
        auto it = cal_cache.find(key);
        if (it == cal_cache.end()) {
            it = cal_cache.emplace(key, cpu_exec->calibrate(d)).first;
        }
        moe_cpu_cost[size_t(mi)] = it->second;
        if (it->second.valid() && size_t(mi) < moe_slot_bytes.size() && moe_slot_bytes[size_t(mi)] > 0) {
            cpu_bw_sum += double(moe_slot_bytes[size_t(mi)]) / (it->second.estimate_ms(1) * 1.0e6);
            ++cpu_bw_n;
        }
    }
    const double avg_cpu_gbps = cpu_bw_n > 0 ? (cpu_bw_sum / double(cpu_bw_n)) : 0.0;
    const size_t scr_b = (bank && bank->transient_scratch_slots() > 0 && max_moe_slot_bytes > 0)
                             ? (max_moe_slot_bytes * size_t(bank->transient_scratch_slots()))
                             : 0u;
    std::fprintf(stderr,
                 "nemochonk: blocks %d..%d, host-tier CPU lane calibrated (%d/%d MoE, %d threads, %.1f MiB GPU scratch, %.1f GB/s PCIe, %.1f GB/s DDR, %.1f GB/s CPU)\n",
                 lo, hi - 1, eligible_n, n_local_moe, cpu_exec->threads(),
                 double(scr_b) / double(size_t(1) << 20), pcie_h2d_gbps, host_ddr_gbps, avg_cpu_gbps);
}

void NemoChonkCuda::detach_host_tier_from_bank(const char * what) {
    if (!drain_streams()) {
        throw std::runtime_error(std::string("nemochonk: CUDA stream drain failed ") + what);
    }
    sw_cache.release();
    if (host_tier_enabled_in_bank) {
        // Clear policy flags before calling set_host_tier(nullptr) because MixedExpertCache resets
        // s.tier = nullptr even if cudaStreamSynchronize() fails and throws.
        host_tier_enabled_in_bank = false;
        host_tier_partial_ram = false;
        host_tier_scan_bypass = false;
        host_tier_copy_back = false;
        host_tier_discard_pages->store(false, std::memory_order_relaxed);
        bank->set_host_tier(nullptr);
    }
    nemochonk_check(cudaDeviceSynchronize(), what);
    host_tier->complete(host_tier->mark() + 1);
}

bool NemoChonkCuda::apply_host_tier_bank_policy(int attached, int before) {
    const size_t chunk_b = host_tier->chunk_bytes();
    const int min_blocks = std::max(cfg.n_expert_used * 2, 32);
    bool class_ok = attached >= host_tier_min_viable_chunks;
    for (const auto & lw : local) {
        if (!lw.has_moe || lw.float_experts[0].p) continue;
        if (!host_tier->has_layer(lw.moe_idx) || host_tier->class_active_blocks(lw.moe_idx) < min_blocks) {
            class_ok = false;
            break;
        }
    }
    if (class_ok && mtp.loaded && mtp.layer.has_moe && !mtp.layer.float_experts[0].p) {
        if (!host_tier->has_layer(mtp.layer.moe_idx) || host_tier->class_active_blocks(mtp.layer.moe_idx) < min_blocks) {
            class_ok = false;
        }
    }
    if (!class_ok) {
        for (int k = host_tier->chunks() - 1; k >= 0; --k) {
            if (host_tier->attached(k)) free_host_tier_chunk(k, host_tier->detach(k));
        }
        host_tier_partial_ram = false;
        host_tier_scan_bypass = false;
        host_tier_copy_back = false;
        host_tier_discard_pages->store(false, std::memory_order_relaxed);
        if (before > 0) {
            std::fprintf(stderr, "nemochonk: blocks %d..%d, pinned host expert tier detached under RAM pressure\n",
                         lo, hi - 1);
        }
        return false;
    }

    const size_t attached_bytes = size_t(attached) * chunk_b;
    const bool disjoint_cb = host_tier_disjoint_copy_back(attached_bytes, host_tier_total_experts_b, host_tier_vram_bank_b);
    const bool cb = disjoint_cb || host_tier_needs_copy_back(attached_bytes, host_tier_total_experts_b, host_tier_vram_bank_b);
    const bool true_partial_ram = tqllm::host_tier_partial_ram(attached_bytes, host_tier_total_experts_b,
                                                               cb ? host_tier_vram_bank_b : 0u);
    const bool partial_ram = disjoint_cb || true_partial_ram;
    const bool model_exceeds_ram =
        host_ram_bytes() > 0 && std::max(host_tier_model_experts_b, host_tier_model_total_b) > host_ram_bytes();
    const bool discard_pages = host_tier_should_discard_pages(
        partial_ram, attached_bytes, host_tier_total_experts_b,
        host_tier_model_experts_b, host_ram_bytes(), model_exceeds_ram);

    // Commit tier + bank state BEFORE exposing policy flags so a throw never leaves stale flags active.
    host_tier->set_frequency_admission(true_partial_ram);
    bank->set_host_tier(host_tier.get(), /*prefetch=*/false, /*copy_back=*/cb,
                        /*scan_bypass=*/true_partial_ram, /*decode_exclusive=*/true_partial_ram && !cb);
    host_tier_partial_ram = partial_ram;
    host_tier_scan_bypass = true_partial_ram;
    host_tier_copy_back = cb;
    host_tier_discard_pages->store(discard_pages, std::memory_order_relaxed);
    host_tier_enabled_in_bank = true;
    return true;
}

void NemoChonkCuda::fit_host_tier() {
    if (!host_tier || !bank || host_tier->chunks() <= 0 || host_tier_min_viable_chunks > host_tier->chunks()) return;
    const NemoChonkScopedDevice dev_guard(owner_dev);
    const size_t chunk_b = host_tier->chunk_bytes();
    const size_t local_ranks = size_t(std::max(1, tp ? tp->local_ranks() : 1));
    const int before = host_tier->attached_chunks();
    const int max_target = (host_tier_target_chunks > 0)
                               ? std::min(host_tier->chunks(), host_tier_target_chunks)
                               : host_tier->chunks();
    const size_t cur_avail = host_available_ram_bytes();
    const bool want_detach = before > 0 && cur_avail < host_tier_reserve_b;
    // Leave per-rank headroom on initial fit (preventing downstream ranks from starving upstream ranks or lazy
    // host buffers) and 1 extra chunk of hysteresis on later re-attaches so drain_idle never oscillates.
    const size_t attach_reserve = host_tier_fitted_once
        ? (host_tier_reserve_b + chunk_b)
        : (host_tier_reserve_b + (local_ranks > 1u ? local_ranks * chunk_b : size_t(0)));
    const int target_add = !want_detach
        ? host_tier_attach_chunks(before, max_target, host_tier_min_viable_chunks,
                                  uint64_t(cur_avail), uint64_t(attach_reserve), uint64_t(chunk_b),
                                  !host_tier_fitted_once, int(local_ranks))
        : 0;
    const bool first_fit = !host_tier_fitted_once;
    const bool want_attach = target_add > 0;
    host_tier_fitted_once = true;
    if (!want_detach && !want_attach) return;

    try {
        detach_host_tier_from_bank("before fitting host expert tier");

        if (want_detach) {
            const size_t target = host_tier_reserve_b + chunk_b;
            for (int k = host_tier->chunks() - 1; k >= 0 && host_available_ram_bytes() < target; --k) {
                if (host_tier->attached(k)) free_host_tier_chunk(k, host_tier->detach(k));
            }
        } else {
            // Reclaim clean GGUF page cache left over from load_weights() before faulting GiBs of 2 MiB THP
            // chunks so Linux allocates contiguous hugepages immediately without synchronous compaction or swap.
            const bool model_exceeds_ram =
                host_ram_bytes() > 0 && std::max(host_tier_model_experts_b, host_tier_model_total_b) > host_ram_bytes();
            if (first_fit && model_exceeds_ram) {
                for (const auto & m : maps) {
                    if (m) (void)m->discard_pages();
                }
            }
            // Calibrate PCIe/DDR/CPU before pinning GiBs of host RAM to avoid page-compaction jitter.
            calibrate_cpu_lane_once();
            int added = 0;
            for (int k = 0; k < host_tier->chunks() && added < target_add; ++k) {
                if (host_tier->attached(k)) continue;
                if (host_available_ram_bytes() < attach_reserve + chunk_b) break;
                char * m = alloc_host_tier_chunk(k, chunk_b);
                if (!m) break;
                try {
                    host_tier->attach(k, m);
                } catch (...) {
                    free_host_tier_chunk(k, m);
                    throw;
                }
                ++added;
            }
        }

        const int attached = host_tier->attached_chunks();
        if (!apply_host_tier_bank_policy(attached, before)) return;
        const size_t attached_bytes = size_t(attached) * chunk_b;
        if (attached != before) {
            std::fprintf(stderr, "nemochonk: blocks %d..%d, pinned host expert tier %d/%d chunks (%d blocks, %.2f GiB%s)\n",
                         lo, hi - 1, attached, max_target, host_tier->blocks(),
                         double(attached_bytes) / double(size_t(1) << 30),
                         host_tier_copy_back ? ", copy-back" : (host_tier_partial_ram ? ", partial-RAM" : ""));
        }
    } catch (...) {
        fail();
        throw;
    }
}

void NemoChonkCuda::rebalance_host_tier_across_ranks() {
    if (!tp || tp->world() <= 1 || tp->local_ranks() != tp->world()) return;
    const int max_steps = std::max(4, tp->world() * 2);
    if (host_tier_rebalance_steps >= max_steps) return;
    // Skip one post-rebalance request to let donor & receiver caches warm up before measuring misses again,
    // preventing donor cold-start eviction spikes from triggering false reverse shifts.
    if (host_tier_rebalance_cooldown > 0) {
        --host_tier_rebalance_cooldown;
        decode_disk_misses = 0;
        return;
    }
    const NemoChonkScopedDevice dev_guard(owner_dev);
    const bool has_tier = (host_tier && bank && host_tier_enabled_in_bank && host_tier->attached_chunks() > 0);
    // Page-table VRAM for +12 host chunks (~6 GiB) is only ~24 MiB; guard >= 448 MiB decode reserve +
    // lazy pads rather than bank_keep_free + 128 MiB so rebalancing stays active under default `--fit`.
    const size_t rebal_vram_keep =
        kNemoChonkMinDecodeReserve + remaining_lazy_vram_pad() + unbuilt_floor_bytes();
    NemoChonkRebalanceRank mine{};
    mine.attached = has_tier ? int32_t(host_tier->attached_chunks()) : 0;
    mine.max_chunks = has_tier ? int32_t(host_tier->chunks()) : 0;
    mine.min_viable = has_tier ? int32_t(host_tier_min_viable_chunks) : 0;
    mine.decode_misses = decode_disk_misses;
    mine.chunk_bytes = has_tier ? uint64_t(host_tier->chunk_bytes()) : 0u;
    mine.vram_free = uint64_t(device_free_bytes());
    mine.vram_keep = uint64_t(rebal_vram_keep);

    std::vector<NemoChonkRebalanceRank> all(size_t(tp->world()));
    tp->ctl_all_gather(&mine, all.data(), sizeof(mine));
    if (!tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");

    const std::vector<int> deltas = nemochonk_plan_host_tier_rebalance(all);
    const bool any_shift = std::any_of(deltas.begin(), deltas.end(), [](int d) { return d != 0; });
    if (!any_shift) {
        // Decay steady-state miss counters once a large balanced window accumulates so later workload shifts
        // are not drowned out by unbounded historical counts.
        uint64_t tot_m = 0;
        for (const auto & r : all) {
            tot_m = (r.decode_misses > std::numeric_limits<uint64_t>::max() - tot_m)
                        ? std::numeric_limits<uint64_t>::max()
                        : (tot_m + r.decode_misses);
        }
        if (tot_m >= 2000u) decode_disk_misses >>= 1;
        return;
    }

    const int my_delta = deltas[size_t(tp->rank())];
    // Free persistent super-window pinned buffers on all ranks before checking host RAM in Phase 1/2.
    if (drain_streams()) sw_cache.release();

    // Phase 1: donor rank detaches chunks and frees pinned RAM BEFORE receiver allocates.
    uint64_t freed_bytes = 0;
    int donor_before = 0;
    if (my_delta < 0) {
        donor_before = host_tier->attached_chunks();
        const size_t chunk_b = host_tier->chunk_bytes();
        detach_host_tier_from_bank("during host-tier rebalance (donor)");
        int detached = 0;
        for (int k = host_tier->chunks() - 1; k >= 0 && detached < -my_delta; --k) {
            if (!host_tier->attached(k)) continue;
            free_host_tier_chunk(k, host_tier->detach(k));
            freed_bytes += uint64_t(chunk_b);
            ++detached;
        }
        const int attached = host_tier->attached_chunks();
        (void)apply_host_tier_bank_policy(attached, donor_before);
        host_tier_target_chunks = host_tier->attached_chunks();
    }

    // Barrier 1: confirm exact bytes freed by donor before receiver pins them.
    std::vector<uint64_t> all_freed(size_t(tp->world()), 0);
    tp->ctl_all_gather(&freed_bytes, all_freed.data(), sizeof(freed_bytes));
    if (!tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
    uint64_t total_freed = 0;
    for (uint64_t b : all_freed) total_freed += b;

    // Phase 2: receiver rank pins up to the freed byte budget while guarding host RAM and VRAM page-table headroom.
    uint64_t pinned_bytes = 0;
    if (my_delta > 0 && total_freed >= host_tier->chunk_bytes()) {
        const int before = host_tier->attached_chunks();
        const size_t chunk_b = host_tier->chunk_bytes();
        const int can_add = std::min(my_delta, int(total_freed / chunk_b));
        const size_t vram_floor = rebal_vram_keep + (size_t(64) << 20);
        if (can_add > 0 &&
            host_available_ram_bytes() >= host_tier_reserve_b + chunk_b &&
            device_free_bytes() > vram_floor) {
            detach_host_tier_from_bank("during host-tier rebalance (receiver)");
            int added = 0;
            for (int k = 0; k < host_tier->chunks() && added < can_add; ++k) {
                if (host_tier->attached(k)) continue;
                if (host_available_ram_bytes() < host_tier_reserve_b + chunk_b) break;
                if (device_free_bytes() <= vram_floor) break;
                char * m = alloc_host_tier_chunk(k, chunk_b);
                if (!m) break;
                try {
                    host_tier->attach(k, m);
                } catch (...) {
                    free_host_tier_chunk(k, m);
                    throw;
                }
                pinned_bytes += uint64_t(chunk_b);
                ++added;
            }
            const int attached = host_tier->attached_chunks();
            if (apply_host_tier_bank_policy(attached, before) && added > 0) {
                std::fprintf(stderr,
                             "nemochonk: blocks %d..%d, host-tier rebalance receiver %d -> %d chunks (+%.2f GiB; misses=%llu)\n",
                             lo, hi - 1, before, attached, double(pinned_bytes) / double(size_t(1) << 30),
                             static_cast<unsigned long long>(mine.decode_misses));
            }
            host_tier_target_chunks = std::max(host_tier_target_chunks, host_tier->attached_chunks());
        }
    }

    // Barrier 2: report exact bytes pinned by receiver so donor reclaims any unpinned remainder (zero net loss).
    std::vector<uint64_t> all_pinned(size_t(tp->world()), 0);
    tp->ctl_all_gather(&pinned_bytes, all_pinned.data(), sizeof(pinned_bytes));
    if (!tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
    uint64_t total_pinned = 0;
    for (uint64_t b : all_pinned) total_pinned += b;

    if (my_delta < 0 && freed_bytes > 0) {
        const size_t chunk_b = host_tier->chunk_bytes();
        const uint64_t unpinned = freed_bytes > total_pinned ? (freed_bytes - total_pinned) : 0u;
        const int reclaim = int(unpinned / chunk_b);
        if (reclaim > 0 && host_available_ram_bytes() >= host_tier_reserve_b + chunk_b) {
            const int cur_before = host_tier->attached_chunks();
            detach_host_tier_from_bank("during host-tier rebalance (donor reclaim)");
            int added = 0;
            for (int k = 0; k < host_tier->chunks() && added < reclaim; ++k) {
                if (host_tier->attached(k)) continue;
                if (host_available_ram_bytes() < host_tier_reserve_b + chunk_b) break;
                char * m = alloc_host_tier_chunk(k, chunk_b);
                if (!m) break;
                try {
                    host_tier->attach(k, m);
                } catch (...) {
                    free_host_tier_chunk(k, m);
                    throw;
                }
                ++added;
            }
            const int attached = host_tier->attached_chunks();
            (void)apply_host_tier_bank_policy(attached, cur_before);
            host_tier_target_chunks = host_tier->attached_chunks();
        }
        const int final_attached = host_tier->attached_chunks();
        if (final_attached < donor_before) {
            std::fprintf(stderr,
                         "nemochonk: blocks %d..%d, host-tier rebalance donor %d -> %d chunks (-%.2f GiB; misses=%llu)\n",
                         lo, hi - 1, donor_before, final_attached,
                         double(size_t(donor_before - final_attached) * chunk_b) / double(size_t(1) << 30),
                         static_cast<unsigned long long>(mine.decode_misses));
        }
    }

    // Lockstep across all ranks so the step counter, cooldown, and miss window stay identical cluster-wide.
    decode_disk_misses = 0;
    if (total_pinned > 0) {
        ++host_tier_rebalance_steps;
        host_tier_rebalance_cooldown = 1;
    }
}

int NemoChonkCuda::bank_capacity_for_layer(int layer) const {
    if (!bank || layer < lo || layer >= hi) return 0;
    const int mi = local[size_t(layer - lo)].moe_idx;
    return mi >= 0 ? bank->slots(mi) : 0;
}

}  // namespace tqllm
