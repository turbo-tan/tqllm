#pragma once
// Included at the end of fn_checkpoint.hpp (defines Checkpoint::prepare_gpu_ple and prepare_gpu_embd).

// `keep_host`: host RAM that must stay available beside the table (host_keep_for_requests, memory_plan.hpp)
inline void Checkpoint::prepare_gpu_ple(size_t keep_host) const {
    if (ple_dev_ || !resident || exact_f32() || !has_tensor("per_layer_token_embd.weight")) return;
    const char * env = std::getenv("TQFN_GPU_PLE");
    if (env && *env && std::atoi(env) == 0) return;
    const auto & f = file("per_layer_token_embd.weight");
    if (f.folder()) return;
    const auto & t = f.file().tensors.at("per_layer_token_embd.weight");
    if (t.built() || !tqllm_cuda::fn_ple_gpu_type_supported(t.type) || t.ne.size() != 2 ||
        config.ple_dim <= 0 || t.ne[0] != uint64_t(config.ple_dim) || (config.ple_dim % 32) || t.ne[1] == 0)
        return;
    if (config.ple.ngram < 2 || config.ple.ngram > tqllm_cuda::kMaxPleNgram || config.ple.heads_per_ngram <= 0) return;
    const int num_heads = (config.ple.ngram - 1) * config.ple.heads_per_ngram;
    if (int64_t(num_heads) * int64_t(config.ple_dim) != int64_t(config.hidden)) return;
    if (config.ple.multipliers.size() < size_t(config.ple.ngram) ||
        config.ple.vocab_sizes.size() < size_t(num_heads) ||
        config.ple.offsets.size() < size_t(num_heads))
        return;
    uint64_t blk = 0, bpb = 0;
    if (!tqllm::gguf_block_layout(t.type, blk, bpb) || !blk || (uint64_t(config.ple_dim) % blk) != 0) return;
    const uint64_t row_b = (uint64_t(config.ple_dim) / blk) * bpb;
    if (!row_b || t.bytes / row_b < t.ne[1]) return;
    for (int hd = 0; hd < num_heads; ++hd) {
        const uint64_t vs = config.ple.vocab_sizes[size_t(hd)], off = config.ple.offsets[size_t(hd)];
        if (vs == 0 || off > t.ne[1] || vs > t.ne[1] - off) return;
    }

    std::ifstream mi("/proc/meminfo");
    const std::string mem_text((std::istreambuf_iterator<char>(mi)), std::istreambuf_iterator<char>());
    const size_t avail = tqllm::host_available_bytes(mem_text);
    if (!f.is_warmed("per_layer_token_embd.weight")) {
        const std::string msg = tqllm::flashnext::format_gpu_table_unwarmed_warning(
            "PLE", size_t(t.bytes), avail, "using host gather (~35-40% slower decode)");
        std::fputs(msg.c_str(), stderr);
        return;
    }

    const auto v = f.tensor("per_layer_token_embd.weight");
    if (!v.data || (uintptr_t(v.data) & 1u) != 0u || v.size / row_b < t.ne[1]) return;
    if (!tqllm::flashnext::optional_pin_fits(v.size, avail, keep_host)) {
        const std::string msg = tqllm::flashnext::format_gpu_table_skip_warning(
            "PLE", v.size, avail, keep_host, "using host gather (~35-40% slower decode)", "avail");
        std::fputs(msg.c_str(), stderr);
        return;
    }

    const auto pages = f.shared_pages("per_layer_token_embd.weight");  // outlives the guard's registration
    struct PinGuard {
        void * reg_lo = nullptr;
        size_t reg_bytes = 0;
        const MappedGguf * reg_file = nullptr;
        void * host_alloc = nullptr;
        void release() noexcept {
            if (reg_lo) {
                (void) cudaHostUnregister(reg_lo);
                tqllm::unnote_registered_file_bytes(reg_bytes);
                reg_lo = nullptr; reg_bytes = 0; reg_file = nullptr;
            }
            if (host_alloc) { (void) cudaFreeHost(host_alloc); host_alloc = nullptr; }
        }
        ~PinGuard() { release(); }
    } guard;

    void * dev_ptr = nullptr;
    if (pages.size) {
        void * const lo = const_cast<char *>(pages.base.get());
        for (unsigned rf : {unsigned(cudaHostRegisterMapped | cudaHostRegisterReadOnly), unsigned(cudaHostRegisterMapped)}) {
            if (cudaHostRegister(lo, pages.size, rf) != cudaSuccess) { (void) cudaGetLastError(); continue; }
            void * dev_lo = nullptr;
            if (cudaHostGetDevicePointer(&dev_lo, lo, 0) == cudaSuccess && dev_lo) {
                guard.reg_lo = lo;
                guard.reg_bytes = pages.size;
                guard.reg_file = &f;
                tqllm::note_registered_file_bytes(guard.reg_bytes);
                dev_ptr = static_cast<uint8_t *>(dev_lo) + (pages.data - pages.base.get());
                break;
            }
            (void) cudaGetLastError();
            (void) cudaHostUnregister(lo);
        }
    }
    if (!dev_ptr) {
        void * hp = nullptr;
        // a network drive, WSL or a driver that refuses the file's pages: a pinned copy (the RAM rule above counted it), else the CPU
        const bool copied = cudaHostAlloc(&hp, v.size, cudaHostAllocMapped) == cudaSuccess && hp;
        std::fprintf(stderr, "tqllm: per-layer token embedding: its file pages cannot be pinned here, %s\n",
                     copied ? "using a pinned copy in RAM" : "the CPU reads it");
        if (!copied) { (void) cudaGetLastError(); return; }
        guard.host_alloc = hp;
        const int nt = 8;
        std::vector<std::thread> th;
        th.reserve(nt);
        for (int i = 0; i < nt; ++i) {
            const size_t b = (v.size * size_t(i)) / size_t(nt), e = (v.size * size_t(i + 1)) / size_t(nt);
            th.emplace_back([&, b, e] { std::memcpy(static_cast<char *>(hp) + b, v.data + b, e - b); });
        }
        for (auto & t_h : th) t_h.join();
        void * dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || !dp) { (void) cudaGetLastError(); return; }
        dev_ptr = dp;
    }

    try {
        PersistentAlloc keep;
        const size_t m_sz = config.ple.multipliers.size();
        const size_t o_sz = config.ple.offsets.size();
        const size_t v_sz = config.ple.vocab_sizes.size();
        auto hbuf = std::make_unique<Device<uint64_t>>(m_sz + o_sz + v_sz);
        std::vector<uint64_t> flat;
        flat.reserve(m_sz + o_sz + v_sz);
        flat.insert(flat.end(), config.ple.multipliers.begin(), config.ple.multipliers.end());
        flat.insert(flat.end(), config.ple.offsets.begin(), config.ple.offsets.end());
        flat.insert(flat.end(), config.ple.vocab_sizes.begin(), config.ple.vocab_sizes.end());
        hbuf->put(flat);
        ple_hash_dev_ = std::move(hbuf);
        ple_hash_cfg_ = {config.ple.ngram, config.ple.heads_per_ngram, config.ple.eos, config.ple_dim,
                         ple_hash_dev_->p, ple_hash_dev_->p + m_sz, ple_hash_dev_->p + m_sz + o_sz};
        ple_host_reg_ = guard.reg_lo;
        if (guard.reg_lo) ple_host_pages_ = pages;
        ple_host_reg_bytes_ = guard.reg_bytes;
        ple_reg_file_ = guard.reg_file;
        ple_host_alloc_ = guard.host_alloc;
        guard.reg_lo = nullptr;
        guard.reg_bytes = 0;
        guard.reg_file = nullptr;
        guard.host_alloc = nullptr;
        ple_dev_ = static_cast<const uint8_t *>(dev_ptr);
        ple_type_ = t.type;
        std::fprintf(stderr, "tqllm: per-layer token embedding mapped to device (%.1f GB)\n", double(v.size) / 1e9);
    } catch (const std::exception &) {
        (void) cudaGetLastError();
    }
}

inline void Checkpoint::prepare_gpu_embd(size_t keep_free) const {
    if (gpu_embd_ || !resident || exact_f32() || config.hidden <= 0 || (config.hidden % 256) ||
        !has_tensor("token_embd.weight"))
        return;
    const auto & f = file("token_embd.weight");
    if (f.folder()) return;
    const auto & t = f.file().tensors.at("token_embd.weight");
    if (t.built() || !tqllm_cuda::fn_embd_gpu_type_supported(t.type) || t.ne.size() != 2 ||
        t.ne[0] != uint64_t(config.hidden) || t.ne[1] == 0 ||
        t.ne[1] > uint64_t(std::numeric_limits<int>::max()))
        return;
    uint64_t blk = 0, bpb = 0;
    if (!tqllm::gguf_block_layout(t.type, blk, bpb) || !blk || (uint64_t(config.hidden) % blk) != 0) return;
    const uint64_t row_b = (uint64_t(config.hidden) / blk) * bpb;
    const auto raw = f.tensor("token_embd.weight");
    if (!row_b || !raw.data || raw.size / row_b < t.ne[1]) return;
    const size_t min_keep = tqllm::flashnext::context_keep(tqllm::flashnext::MemShape{}, tqllm::flashnext::MemRun{}).reserve;
    const size_t margin = std::max(keep_free, min_keep);
    const size_t free_b = tqllm::device_free_bytes();
    if (!tqllm::flashnext::optional_pin_fits(raw.size, free_b, margin)) {
        if (!gpu_embd_skip_warned_) {
            const std::string msg = tqllm::flashnext::format_gpu_table_skip_warning(
                "token_embd", raw.size, free_b, margin, "using host lookup", "free");
            std::fputs(msg.c_str(), stderr);
            gpu_embd_skip_warned_ = true;
        }
        return;
    }
    try {
        PersistentAlloc keep;
        auto buf = std::make_unique<Device<uint8_t>>(raw.size);
        ck(cudaMemcpy(buf->p, raw.data, raw.size, cudaMemcpyHostToDevice));
        gpu_embd_ = std::move(buf);
        gpu_embd_vocab_ = int(t.ne[1]);
        gpu_embd_type_ = t.type;
        gpu_embd_skip_warned_ = false;
    } catch (const std::exception &) {
        (void) cudaGetLastError();
    }
}

inline size_t Checkpoint::release_gpu_embd() const {
    const size_t b = gpu_embd_bytes();
    if (!b) return 0;
    ck(cudaDeviceSynchronize());
    gpu_embd_.reset();
    gpu_embd_vocab_ = 0;
    gpu_embd_type_ = 0;
    return b;
}

inline size_t Checkpoint::release_fp8_if_needed(bool keep_buffers) const {
    const size_t before = fp8_device_bytes();
    if (!before) return 0;
    const size_t free_b = tqllm::device_free_bytes();
    const size_t keep_b = tqllm::prefill_add_sat(
        tqllm::flashnext::fp8_unplanned_keep_bytes(run.tune.reserve_set, run.tune.reserve_mb, tqllm::has_mma_m16n8()),
        4 * tqllm::flashnext::bank_tier_keep_bytes(false, true));
    if (tqllm::flashnext::should_release_fp8_prefill(keep_buffers, fp8_resident_bytes(), free_b, keep_b))
        (void) release_fp8_prefill();
    else
        fp8_tmp_.reset();
    if (tqllm::flashnext::should_release_head_fp8(keep_buffers, free_b, keep_b))
        head_fp8_.reset();
    (void) shrink_fp8_x();
    const size_t after = fp8_device_bytes();
    return before > after ? before - after : 0;
}

inline tqllm::flashnext::Fp8PrefillConfig Checkpoint::fp8_prefill_config(int tokens, int sub, bool batch_mode, bool mtp_inline) const {
    const bool has_eh = !batch_mode && has_mtp && mtp_inline;
    return {tqllm_cuda::Fp8Gemm::mxfp8_supported(), run.exact_strict,
            dense_int8_mode() || f32_q6_projection || exact_f32() || cpu_q8_projection, run.prefill_mxfp8_override,
            tokens, batch_mode ? 1 : run.tune.dense_min, sub, config.hidden, max_dense_x_cols, max_dense_w_elems,
            batch_mode ? 0 : fp8_prefill_device_bytes(), batch_mode ? 0 : fp8_resident_bytes(),
            has_eh ? config.hc : 0, has_eh ? (mtp_split_eh ? config.hidden : 2 * config.hidden) : 0,
            tqllm_cuda::Fp8Gemm::kDefaultWsBytes, tqllm_cuda::Fp8Gemm::kCompactWsBytes};
}

inline bool Checkpoint::evict_fp8_res_to_plan() const {
    if (!fp8_ || !rt.fp8_planned) return false;
    if (fp8_->resident_used() <= rt.fp8_plan.res_budget) { fp8_->set_res_budget(rt.fp8_plan.res_budget); return false; }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return false;
    const size_t freed = fp8_->evict_res_to(rt.fp8_plan.res_budget);
    if (freed) ++rt.kv_epoch;
    return freed > 0;
}

inline bool Checkpoint::shrink_fp8_to_plan() const {
    if (!fp8_ || !rt.fp8_planned || rt.fp8_plan.mode != tqllm::flashnext::Fp8PrefillMode::Compact) return false;
    if (!fp8_->needs_shrink(rt.fp8_plan.max_w, rt.fp8_plan.init_x, rt.fp8_plan.max_rows, rt.fp8_plan.max_tok, rt.fp8_plan.ws_bytes))
        return false;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return false;
    const size_t freed = fp8_->shrink_to(rt.fp8_plan.max_w, rt.fp8_plan.init_x, rt.fp8_plan.max_rows, rt.fp8_plan.max_tok,
                                         rt.fp8_plan.res_budget, rt.fp8_plan.ws_bytes);
    if (freed) ++rt.kv_epoch;
    return freed > 0;
}

inline bool Checkpoint::sync_fp8_to_plan() const {
    if (!fp8_) return false;
    if (!rt.fp8_planned) return true;
    const bool shrink = rt.fp8_plan.mode == tqllm::flashnext::Fp8PrefillMode::Compact &&
        fp8_->needs_shrink(rt.fp8_plan.max_w, rt.fp8_plan.init_x, rt.fp8_plan.max_rows, rt.fp8_plan.max_tok, rt.fp8_plan.ws_bytes);
    if (!shrink && fp8_->resident_used() <= rt.fp8_plan.res_budget) { fp8_->set_res_budget(rt.fp8_plan.res_budget); return true; }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return false;
    const size_t freed = shrink ? fp8_->shrink_to(rt.fp8_plan.max_w, rt.fp8_plan.init_x, rt.fp8_plan.max_rows, rt.fp8_plan.max_tok,
                                                  rt.fp8_plan.res_budget, rt.fp8_plan.ws_bytes)
                                : fp8_->evict_res_to(rt.fp8_plan.res_budget);
    if (freed) ++rt.kv_epoch;
    return true;
}

inline bool Checkpoint::ensure_fp8() const {
    if (!prefill_mxfp8_on()) return false;
    if (fp8_) return sync_fp8_to_plan();
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return false;
    tqllm::flashnext::Fp8PrefillPlan plan = rt.fp8_plan;
    if (!rt.fp8_planned) {
        const size_t fr = tqllm::device_free_bytes();
        const size_t keep = tqllm::flashnext::fp8_unplanned_keep_bytes(run.tune.reserve_set, run.tune.reserve_mb, tqllm::has_mma_m16n8());
        const auto cfg = fp8_prefill_config(rt.block_seqs > 1 ? 256 : std::max(1, run.tune.dense_min), run.tune.sub, rt.block_seqs > 1);
        plan = tqllm::flashnext::select_fp8_prefill_plan(cfg, fr > keep ? fr - keep : 0);
    }
    if (plan.mode == tqllm::flashnext::Fp8PrefillMode::Off || tqllm::device_free_bytes() < plan.add_bytes) return false;
    PersistentAlloc keep;
    auto g = std::make_unique<tqllm_cuda::Fp8Gemm>();
    g->init(plan.max_w, plan.init_x, plan.max_rows, plan.max_tok, plan.res_budget, plan.ws_bytes);
    fp8_ = std::move(g);
    return true;
}

inline bool Checkpoint::ensure_head_fp8(int rows, int k, int max_count, const void * key, bool alloc_logits) const {
    const size_t keep = tqllm::flashnext::fp8_unplanned_keep_bytes(run.tune.reserve_set, run.tune.reserve_mb, tqllm::has_mma_m16n8());
    if (head_fp8_) {
        const size_t rem = head_fp8_->res_budget() > head_fp8_->resident_used() ? head_fp8_->res_budget() - head_fp8_->resident_used() : 0;
        return tqllm::flashnext::head_fp8_reuse_fits(run.exact_strict, tqllm::device_free_bytes(), rows, k, max_count, keep,
            key && head_fp8_->cached(key), fp8_tmp_ ? fp8_tmp_->count * sizeof(__half) : 0, head_fp8_->w8_cap(),
            head_fp8_->mx_sw_cap(), head_fp8_->x8_cap(), head_fp8_->mx_sx_cap(), rem,
            dfl_head_logits_ ? dfl_head_logits_->count * sizeof(float) : 0, alloc_logits);
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return false;
    const size_t ws = tqllm_cuda::Fp8Gemm::kDefaultWsBytes;
    if (!tqllm::flashnext::head_fp8_fits(run.exact_strict, tqllm::device_free_bytes(), rows, k, ws, keep, max_count)) return false;
    const size_t need = size_t(rows) * size_t(k) + tqllm_cuda::Fp8Gemm::mxfp8_scale_bytes(rows, k) + ws;
    PersistentAlloc keep_alloc;
    auto g = std::make_unique<tqllm_cuda::Fp8Gemm>();
    g->init(std::min<size_t>(size_t(rows) * size_t(k), tqllm_cuda::Fp8Gemm::kCompactWsBytes / 2), size_t(k) * 256, rows, 256, need, ws);
    head_fp8_ = std::move(g); return true;
}

inline void Checkpoint::update_dense_bounds() {
    max_dense_w_elems = 0; max_dense_x_cols = 0;
    for (const auto & [name, idx] : owners_) {
        if (name == "token_embd.weight" || name == "per_layer_token_embd.weight" ||
            name == "output.weight" || name == "draft_head" || name.find("_exps") != std::string::npos) continue;
        const auto & t = files_[idx]->file().tensors.at(name);
        if (t.ne.size() == 2 && t.type != GGML_BF16 && t.type != GGML_F32 && t.type != GGML_F16 && t.type != GGML_TQ3_4S) {
            max_dense_w_elems = std::max(max_dense_w_elems, size_t(t.ne[0]) * size_t(t.ne[1]));
            max_dense_x_cols = std::max(max_dense_x_cols, int(t.ne[0]));
        }
    }
}

inline int Checkpoint::requant_hc_mixers_q8() {
    int count = 0;
    for (const auto & [name, idx] : owners_) {
        const bool mixer = name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0 &&
                           (name.find("hc_attn_down") != std::string::npos || name.find("hc_attn_up") != std::string::npos ||
                            name.find("hc_ffn_down") != std::string::npos || name.find("hc_ffn_up") != std::string::npos ||
                            name.rfind("output_hc_down", 0) == 0 || name.rfind("output_hc_up", 0) == 0);
        if (!mixer) continue;
        if (requant_bf16_tensor_q8(*files_[idx], name)) ++count;
    }
    if (count) update_dense_bounds();
    return count;
}
