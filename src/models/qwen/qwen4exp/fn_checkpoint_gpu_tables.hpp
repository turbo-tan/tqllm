#pragma once
// Included at the end of fn_checkpoint.hpp (defines Checkpoint::prepare_gpu_ple and prepare_gpu_embd).

namespace tqllm::flashnext {

// Host RAM headroom gate for pinning/copying the per-layer token embedding table on the GPU.
// Pinning file-backed pages via cudaHostRegisterReadOnly converts reclaimable page cache into unevictable memory;
// cudaHostAlloc duplicates the table in RAM. Small test fixtures (< kHostTierChunk / 2) keep kHostTierChunk / 2 free
// so small CI boxes can exercise the path, while production tables keep kSplitHostReserve (20 GiB) free on discrete
// zero-copy mappings or kSplitHostReserve + 3 * kSplitHostFixed (32 GiB) on unified-memory / host-alloc copy paths.
inline bool ple_gpu_pin_fits(size_t bytes, size_t avail, bool unified_memory, bool copy_alloc) {
    const size_t small_floor = size_t(kHostTierChunk) / 2;
    const size_t discrete_reserve = size_t(kSplitHostReserve);
    const size_t unified_reserve = size_t(kSplitHostReserve + 3 * kSplitHostFixed);
    const size_t reserve = bytes < small_floor
        ? small_floor
        : ((unified_memory || copy_alloc) ? unified_reserve : discrete_reserve);
    return avail >= bytes && avail - bytes >= reserve;
}

}  // namespace tqllm::flashnext

inline void Checkpoint::prepare_gpu_ple() const {
    if (ple_dev_ || !resident || exact_f32() || !has_tensor("per_layer_token_embd.weight")) return;
    const char * env = std::getenv("TQFN_GPU_PLE");
    if (env && *env && std::atoi(env) == 0) return;
    const auto & f = file("per_layer_token_embd.weight");
    if (f.folder() || !f.is_warmed("per_layer_token_embd.weight")) return;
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
    const auto v = f.tensor("per_layer_token_embd.weight");
    if (!row_b || !v.data || (uintptr_t(v.data) & 1u) != 0u || v.size / row_b < t.ne[1]) return;
    for (int hd = 0; hd < num_heads; ++hd) {
        const uint64_t vs = config.ple.vocab_sizes[size_t(hd)], off = config.ple.offsets[size_t(hd)];
        if (vs == 0 || off > t.ne[1] || vs > t.ne[1] - off) return;
    }

    std::ifstream mi("/proc/meminfo");
    const std::string mem_text((std::istreambuf_iterator<char>(mi)), std::istreambuf_iterator<char>());
    const size_t avail = tqllm::host_available_bytes(mem_text);
    const bool pin_ok = tqllm::flashnext::ple_gpu_pin_fits(v.size, avail, run.unified_memory, /*copy_alloc=*/false);
    const bool copy_ok = tqllm::flashnext::ple_gpu_pin_fits(v.size, avail, run.unified_memory, /*copy_alloc=*/true);
    if (!pin_ok && !copy_ok) {
        if (tqllm::debug_on("graphs") || tqllm::debug_on("mem"))
            std::fprintf(stderr, "tqllm: PLE gpu mapping skipped (%.1f GB table, %.1f GB avail); using host gather\n",
                         v.size / 1e9, avail / 1e9);
        return;
    }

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
    if (pin_ok) {
        const long ps = sysconf(_SC_PAGESIZE);
        const size_t page = ps > 0 ? size_t(ps) : size_t(4096);
        const uintptr_t ptr = uintptr_t(v.data);
        if (ptr <= UINTPTR_MAX - v.size && ptr + v.size <= UINTPTR_MAX - (page - 1)) {
            const uintptr_t lo = ptr & ~(page - 1), hi = (ptr + v.size + page - 1) & ~(page - 1);
            if (hi > lo) {
                for (unsigned rf : {unsigned(cudaHostRegisterMapped | cudaHostRegisterReadOnly),
                                    unsigned(cudaHostRegisterMapped)}) {
                    if (cudaHostRegister(reinterpret_cast<void *>(lo), hi - lo, rf) == cudaSuccess) {
                        void * dev_lo = nullptr;
                        if (cudaHostGetDevicePointer(&dev_lo, reinterpret_cast<void *>(lo), 0) == cudaSuccess && dev_lo) {
                            guard.reg_lo = reinterpret_cast<void *>(lo);
                            guard.reg_bytes = hi - lo;
                            guard.reg_file = &f;
                            tqllm::note_registered_file_bytes(guard.reg_bytes);
                            dev_ptr = static_cast<uint8_t *>(dev_lo) + (ptr - lo);
                            break;
                        }
                        (void) cudaGetLastError();
                        (void) cudaHostUnregister(reinterpret_cast<void *>(lo));
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
        }
    }
    if (!dev_ptr) {
        if (!copy_ok) {
            if (tqllm::debug_on("graphs") || tqllm::debug_on("mem"))
                std::fprintf(stderr, "tqllm: PLE gpu copy skipped (%.1f GB avail); using host gather\n", avail / 1e9);
            return;
        }
        void * hp = nullptr;
        if (cudaHostAlloc(&hp, v.size, cudaHostAllocMapped) != cudaSuccess || !hp) { (void) cudaGetLastError(); return; }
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
    if (free_b <= margin || free_b - margin < raw.size) return;
    try {
        PersistentAlloc keep;
        auto buf = std::make_unique<Device<uint8_t>>(raw.size);
        ck(cudaMemcpy(buf->p, raw.data, raw.size, cudaMemcpyHostToDevice));
        gpu_embd_ = std::move(buf);
        gpu_embd_vocab_ = int(t.ne[1]);
        gpu_embd_type_ = t.type;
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
