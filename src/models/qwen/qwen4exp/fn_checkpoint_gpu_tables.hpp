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
