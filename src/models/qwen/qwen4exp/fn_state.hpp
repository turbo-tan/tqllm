#pragma once
// Flash-Next per-sequence state: GDN recurrent state, attention K/V buffers and QSA indexer keys.
#include "fn_checkpoint.hpp"
#include "core/pinned_host.hpp"
#include "decode_rules.hpp"
#include "memory_plan.hpp"
#include "fn_loop_cuda.cuh"
struct RecurrentState {
    std::unique_ptr<Device<float>> history, state;
    // speculative mode: state after every token, the block's conv inputs and the history before it (rollback)
    bool spec = false, state_f16 = false; int last_n = 0; std::unique_ptr<Device<float>> qkv_saved, old_history; std::unique_ptr<Device<float>> state2, history2;  // double buffers
    // TQFN_GDN_REPLAY: keep the block's GDN inputs; accept(m) reruns the first m tokens from state2 (the pre-block state)
    std::unique_ptr<Device<float>> conv_saved, a_saved, b_saved, replay_out, qk_ws, gates_ws;
    const float * neg_a = nullptr, * bias = nullptr; int kh = 0, vh = 0, dim = 0, channels = 0; float eps = 0.f;
};
// Attention K or V rows in one reserved address range, mapped page by page to device or pinned host memory (CUDA VMM,
// the 27B engine's KvMemory): after a long prompt the oldest pages move to the host at the same addresses, so the kernels
// keep one pointer and decode reads the selected host rows over PCIe; the freed device memory goes back to expert banks.
struct KvBuf;
// Host K/V on (decode_rules.hpp kv_host_on): TQFN_KV_HOST or the default for this GPU, decided once
inline bool kv_host_enabled(const Checkpoint * cp = nullptr);
struct KvBuf {
    __nv_bfloat16 * p = nullptr; size_t bytes = 0, page = 0, span = 0; std::vector<uint8_t> on_host; bool vmm = false;
    static tqllm::KvMemory & mem() { static auto m = tqllm::make_cuda_kv_memory(nullptr); return *m; }
    static void * staging(size_t n) { static tqllm::PinnedArray<char> page; return page.reserve(n, "attention K/V page move"); }  // one pinned page
    char * at(size_t i) const { return reinterpret_cast<char *>(p) + i * page; }
    // the pages are mapped outside the async pool: blocks the pool keeps after their free (a prefill's temporaries) go
    // back first (3090, 1.8K prompt with every expert resident: "out of memory: attention KV page" at 1.65 GB free)
    static bool trim_pool() {
        return cudaDeviceSynchronize() == cudaSuccess && tqllm::trim_device_pool() == cudaSuccess;
    }
    // most: the bytes a kept sequence may grow to (the slot context's rows; grow): VMM buffers reserve that address range
    // and map only n bytes of it
    size_t reserved = 0;
    // device_share: the device bytes the memory plan gave this buffer (kv_page_on_device); SIZE_MAX = all of it
    size_t device_share = SIZE_MAX;
    // a page on the device when the share allows and the device maps it (after giving back pooled blocks), else host
    bool map_page(size_t i) {
        auto & m = mem();
        if (tqllm::flashnext::kv_page_on_device(device_bytes(), page, device_share) &&
            (m.map(at(i), page, tqllm::KvTier::device) || (trim_pool() && m.map(at(i), page, tqllm::KvTier::device)))) {
            on_host[i] = 0; return true;
        }
        if (m.map(at(i), page, tqllm::KvTier::host)) { on_host[i] = 1; return true; }
        return false;
    }
    // an unwritten page in host memory, or on the device within the share when the host cannot map it
    bool map_host_page(size_t i) {
        if (mem().map(at(i), page, tqllm::KvTier::host)) { on_host[i] = 1; return true; }
        return map_page(i);
    }
    explicit KvBuf(size_t n, size_t most = 0, bool allow_vmm = kv_host_enabled(), size_t init_device_bytes = SIZE_MAX) : bytes(n) {
        auto & m = mem(); const size_t g = m.granule();
        { static const bool log = tqllm::debug_on("seqmem"); if (log) std::fprintf(stderr, "SEQMEM kvbuf %zu KiB asked\n", n >> 10); }
        // host K/V (kv_host_enabled: discrete GPUs by default): VMM pages, so old ones can move to host memory; else
        // plain allocations
        if (g && allow_vmm) {
            page = tqllm::flashnext::kv_page_bytes(n, g); span = (n + page - 1) / page * page;
            reserved = std::max(span, (most + page - 1) / page * page);
            device_share = init_device_bytes == SIZE_MAX ? SIZE_MAX : (init_device_bytes + page - 1) / page * page;
            if (void * va = m.reserve(reserved)) {
                p = static_cast<__nv_bfloat16 *>(va); vmm = true; on_host.assign(span / page, 1);
                // nothing is written yet: every page starts in host memory and each writer brings the rows it writes to the
                // device first, within the share (ensure_range_on_device; decode blocks kv_decode_tail_to_device; a state
                // import place_for_fill). #241 round 3: mapping the share up front took a 16 GB card's last free memory for
                // rows a short request may never write (a 31-token prompt with the default 32768-token reply budget: about
                // 700 MB of K/V pages, about 690 MB free beside the banks), and the QSA indexer allocated next failed
                // "out of memory (qwen4exp_qsa.cu:1209)"
                for (size_t i = 0; i < on_host.size(); ++i)
                    if (!map_host_page(i)) { m.unreserve(p, reserved); throw std::runtime_error(tqllm::pin_refused_text(page, tqllm::is_wsl())); }
                return;
            }
        }
        cudaError_t e = cudaMalloc(reinterpret_cast<void **>(&p), n);
        if (e == cudaErrorMemoryAllocation && trim_pool()) {
            cudaGetLastError();
            e = cudaMalloc(reinterpret_cast<void **>(&p), n);
        }
        ck(e);
    }
    ~KvBuf() { if (vmm) mem().unreserve(p, reserved); else if (p) cudaFree(p); }
    KvBuf(const KvBuf &) = delete; KvBuf & operator=(const KvBuf &) = delete;
    // A fresh VMM buffer about to be filled with `written` bytes at once (conversation state import): the leading
    // kv_fill_host_pages stay on the host and the share goes to the newest written pages, newest first (a page the device
    // cannot map ends it) - host pages stay a prefix of the written ones. Nothing is written yet, so no data moves.
    void place_for_fill(size_t written, size_t front_pages) {
        if (!vmm) return;
        auto & m = mem();
        const size_t w = std::min(on_host.size(), (written + page - 1) / page);
        const size_t front = tqllm::flashnext::kv_fill_host_pages(written, page, device_share, front_pages);
        for (size_t i = 0; i < front; ++i)
            if (!on_host[i]) {
                m.unmap(at(i), page);
                if (!m.map(at(i), page, tqllm::KvTier::host)) tqllm::kv_lost_mapping("placing an imported attention K/V page");
                on_host[i] = 1;
            }
        for (size_t i = w; i-- > front;) {
            if (!on_host[i]) continue;
            m.unmap(at(i), page);
            if (!map_page(i)) tqllm::kv_lost_mapping("placing an imported attention K/V page");
            if (on_host[i]) break;
        }
    }
    // The plan gave this buffer a new share (a long prompt's kv_plan_rows, and back to the decode share after it; #241).
    // Only unwritten pages change tier, so no data moves and the host pages stay a prefix of the written ones: device
    // pages past the new share go to the host from the end, host pages within it come to the device from the written
    // boundary up (the first the device cannot map ends it). Written pages follow later through kv_to_host and
    // ensure_range_on_device.
    void set_share(size_t share, size_t written) {
        if (!vmm) return;
        device_share = share == SIZE_MAX ? SIZE_MAX : (share + page - 1) / page * page;
        auto & m = mem();
        const size_t w = std::min(on_host.size(), (written + page - 1) / page);
        size_t dev = device_bytes();
        for (size_t i = on_host.size(); i-- > w && dev > device_share;)
            if (!on_host[i]) {
                m.unmap(at(i), page);
                if (!m.map(at(i), page, tqllm::KvTier::host)) tqllm::kv_lost_mapping("lowering an attention K/V share");
                on_host[i] = 1; dev -= page;
            }
        for (size_t i = w; i < on_host.size(); ++i) {
            if (!on_host[i]) continue;
            if (!tqllm::flashnext::kv_page_on_device(dev, page, device_share)) break;
            m.unmap(at(i), page);
            if (m.map(at(i), page, tqllm::KvTier::device) || (trim_pool() && m.map(at(i), page, tqllm::KvTier::device))) {
                on_host[i] = 0; dev += page;
            } else {
                if (!m.map(at(i), page, tqllm::KvTier::host)) tqllm::kv_lost_mapping("raising an attention K/V share");
                break;
            }
        }
    }
    // The last `n` device pages, which nobody has written yet (the caller's count), to the host without a copy; returns their bytes.
    size_t unwritten_to_host(size_t n) {
        size_t done = 0;
        for (size_t i = on_host.size(); i-- > 0 && done < n;)
            if (!on_host[i]) {
                mem().unmap(at(i), page);
                if (!mem().map(at(i), page, tqllm::KvTier::host)) tqllm::kv_lost_mapping("giving back an unwritten attention K/V page");
                on_host[i] = 1; ++done;
            }
        return done * page;
    }
    bool host_is_prefix(size_t written) const { return !page || tqllm::flashnext::kv_host_is_prefix(on_host, (written + page - 1) / page); }
    // A kept sequence's buffer grown to n bytes with its first `keep` bytes: VMM maps pages after the mapped ones inside
    // the reserved range (same address, the host pages stay where they are), in host memory until written (a write
    // promotes them first: ensure_range_on_device); a plain buffer is copied into a new
    // allocation. false (the buffer unchanged) when the memory or the reserved range does not hold it.
    // share: the device share of a buffer of n bytes (kv_init_device_rows), 0 keeps the present one. The share a buffer
    // was made with is capped at its size then, so a grown buffer left with it sent one old row to the host for every new
    // one, and the resumed prompt read those over PCIe (#267). No page moves here: writes map them within the share.
    bool grow(size_t n, size_t keep, size_t share = 0) {
        if (n <= bytes) return true;
        if (vmm) {
            const size_t want = (n + page - 1) / page * page;
            if (want > reserved) return false;
            auto & m = mem(); const size_t had = on_host.size();
            on_host.resize(want / page, 1);
            for (size_t i = had; i < want / page; ++i)  // unwritten: host until written, as in the constructor
                if (!map_host_page(i)) {
                    for (size_t j = had; j < i; ++j) m.unmap(at(j), page);
                    on_host.resize(had);
                    return false;
                }
            span = want; bytes = n;
            if (share && device_share != SIZE_MAX) device_share = (share + page - 1) / page * page;
            return true;
        }
        void * q = nullptr;
        if (cudaMalloc(&q, n) != cudaSuccess) { cudaGetLastError(); return false; }
        ck(cudaMemcpy(q, p, std::min(keep, bytes), cudaMemcpyDeviceToDevice));
        ck(cudaFree(p)); p = static_cast<__nv_bfloat16 *>(q); bytes = n;
        return true;
    }
    // page i to the other tier with its data; false (data and tier unchanged) when the target tier is out of memory
    bool move(size_t i, bool to_host) {
        if (!vmm || bool(on_host[i]) == to_host) return true;
        auto & m = mem(); char * a = at(i); void * st = staging(page);
        ck(cudaMemcpy(st, a, page, cudaMemcpyDefault));
        m.unmap(a, page);
        const auto want = to_host ? tqllm::KvTier::host : tqllm::KvTier::device, back = to_host ? tqllm::KvTier::device : tqllm::KvTier::host;
        const bool ok = m.map(a, page, want);
        if (!ok && !m.map(a, page, back)) tqllm::kv_lost_mapping("moving an attention K/V page (both tiers out of memory)");
        ck(cudaMemcpy(a, st, page, cudaMemcpyDefault));
        if (ok) on_host[i] = to_host;
        return ok;
    }
    size_t page_rows(size_t row) const { return page / row; }
    bool any_host() const { for (auto h : on_host) if (h) return true; return false; }
    bool holds_host_rows(size_t written) const { return page && tqllm::flashnext::kv_host_holds_rows(on_host, (written + page - 1) / page); }
    bool range_on_device(size_t row_bytes, int pos_begin, int pos_end) const {
        if (!vmm || !any_host()) return true;
        if (pos_end <= pos_begin || !row_bytes || !page) return true;
        const size_t p0 = size_t(pos_begin) * row_bytes / page;
        const size_t p1 = (size_t(pos_end) * row_bytes - 1) / page;
        if (p1 >= on_host.size()) return false;
        for (size_t i = p0; i <= p1; ++i) if (on_host[i]) return false;
        return true;
    }
    // trim_pool_first: an unwritten page the device cannot map first gets the pool's cached blocks (a prefill, whose plan
    // counted them); decode keeps them for its next step's scratch
    void ensure_range_on_device(size_t row_bytes, int pos_begin, int pos_end, int written_rows, bool trim_pool_first = true) {
        if (!vmm || pos_end <= pos_begin || !row_bytes || !page) return;
        const size_t p0 = size_t(std::max(0, pos_begin)) * row_bytes / page;
        const size_t p1 = std::min(on_host.size(), (size_t(pos_end) * row_bytes + page - 1) / page);
        if (p0 >= p1) return;
        const size_t written_bytes = size_t(std::max(0, written_rows)) * row_bytes;
        auto & m = mem();
        for (size_t i = p0; i < p1; ++i) {
            if (!on_host[i]) continue;
            // the plan's share is full: the oldest device page (before this range) goes to the host so the range - the
            // rows being written and read next - gets the device; nothing older left means the share is the range itself
            if (!tqllm::flashnext::kv_page_on_device(device_bytes(), page, device_share)) {
                size_t old = 0; while (old < p0 && on_host[old]) ++old;
                if (old >= p0 || !move(old, true)) break;
            }
            if (i * page >= written_bytes) {
                char * a = at(i);
                m.unmap(a, page);
                bool ok = m.map(a, page, tqllm::KvTier::device) || (trim_pool_first && trim_pool() && m.map(a, page, tqllm::KvTier::device));
                // the device is full below the share (a plan share larger than what is free): the oldest device page
                // before the range makes room, so the written rows keep their host pages first
                while (!ok) {
                    size_t old = 0; while (old < p0 && on_host[old]) ++old;
                    if (old >= p0 || !move(old, true)) break;
                    ok = m.map(a, page, tqllm::KvTier::device);
                }
                if (ok) {
                    on_host[i] = 0;
                } else if (!m.map(a, page, tqllm::KvTier::host)) {
                    tqllm::kv_lost_mapping("promoting unwritten attention K/V page");
                } else {
                    break;
                }
            } else if (!move(i, false)) {
                break;
            }
        }
    }
    size_t device_bytes() const {
        if (!vmm) return bytes;
        size_t n = 0;
        for (auto h : on_host) if (!h) n += page;
        return n;
    }
    size_t host_bytes() const {
        if (!vmm) return 0;
        size_t n = 0;
        for (auto h : on_host) if (h) n += page;
        return n;
    }
    // rows (of row_bytes) of the leading pages in host memory: kv_to_host moves the oldest positions
    int host_rows(size_t row_bytes) const {
        size_t n = 0; while (n < on_host.size() && on_host[n]) ++n;
        return int(n * page / row_bytes);
    }
};
inline bool kv_host_enabled(const Checkpoint * cp) {
    if (cp && cp->rt.kv_host_mode >= 0) return cp->rt.kv_host_mode != 0;
    static const bool on = [] {
        int dev = 0, unified = 0; cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&unified, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) unified = 0;
        return tqllm::flashnext::kv_host_on(tqllm::env_string("TQFN_KV_HOST").c_str(), KvBuf::mem().granule() != 0, unified != 0);
    }();
    return on;
}
// The K/V format of the attention layers (src/formats/kv): TQFN_KV=<name>, default bf16 (or engine runtime pick). Flash-Next attends sparsely, so
// the format must implement attend_selected().
inline const tqllm::KvFormat & kv_fmt(const Checkpoint * cp = nullptr) {
    if (cp && cp->rt.kv_fmt) return *cp->rt.kv_fmt;
    static const tqllm::KvFormat * f = [] {
        const std::string resolved = tqllm::flashnext::resolve_fn_kv_name(tqllm::env_string("TQFN_KV").c_str());
        const tqllm::KvFormat * x = tqllm::kv_format(resolved);
        if (!x->selected_ok()) throw std::runtime_error(std::string("Flash-Next: KV format ") + x->name() + " has no selected-position attention");
        return x;
    }();
    return *f;
}
// The K/V format of one layer's attention rows: the trunk's (rt.kv_fmt), except the MTP block (layer == layers), which
// keeps BF16 rows whatever the trunk uses (mtp_kv_prefill writes them so; state export / import move them so). Reading
// those rows as qsa-q8 / qsa-q8q4 (the automatic pick for long contexts) made every MTP draft after a long prompt wrong.
inline int Checkpoint::trunk_state_slots() const {
    return loop_adapter && loop_adapter->active() ? loop_adapter->state_slots(config.layers) : config.layers;
}
inline int Checkpoint::count_attention_slots(bool here) const {
    int n = 0;
    const int slots = trunk_state_slots();
    for (int sl = 0; sl < slots; ++sl) {
        const int phys = (loop_adapter && loop_adapter->active()) ? loop_adapter->phys_layer(sl, config.layers) : sl;
        if (here && run.split && !run.lr.owns(uint32_t(phys))) continue;
        if (has_tensor("blk." + std::to_string(phys) + ".indexer.k_proj.weight")) ++n;
    }
    return n;
}
inline const tqllm::KvFormat & attn_kv_fmt(const Checkpoint & cp, int layer) {
    static const tqllm::KvFormat * bf16 = tqllm::kv_format("bf16");
    return layer >= cp.trunk_state_slots() ? *bf16 : kv_fmt(&cp);
}
inline tqllm_cuda::QsaKvKind fn_kv_kind(const tqllm::KvFormat & f, bool is_key) {
    const char * n = f.name();
    if (std::string(n) == "qsa-q8") return tqllm_cuda::QsaKvKind::Q8;
    if (std::string(n) == "qsa-q8q4") return is_key ? tqllm_cuda::QsaKvKind::Q8 : tqllm_cuda::QsaKvKind::Q4;
    return tqllm_cuda::QsaKvKind::Bf16;
}
inline int fn_kv_host_keep(const Checkpoint & cp) {
    const auto & kf = kv_fmt(&cp);
    const size_t kv_pos = kf.key_bytes(1, cp.attention_kvheads, cp.attention_dim) +
                          kf.value_bytes(1, cp.attention_kvheads, cp.attention_dim);
    const int base = cp.run.kv_host_keep >= 0
        ? cp.run.kv_host_keep
        : tqllm::flashnext::default_kv_host_keep(cp.run.small_card, nullptr, kv_pos);
    return int(tqllm::parse_env_int(tqllm::env_string("TQFN_KV_HOST_KEEP").c_str(), base, 0, INT_MAX));
}
// The device rows of a K/V buffer of `cap` rows: the running prompt's planned rows (rt.kv_plan_rows) when set, never
// below the decode share kv_device_rows; at most the buffer. Every KvBuf site (attention_core, the batched attention,
// mtp_kv_prefill, state import) and DecodeModel::apply_kv_plan_rows use it.
inline size_t kv_init_device_rows(const Checkpoint & cp, size_t cap, size_t kv_keep) {
    const int world = tqllm::flashnext::kv_world(bool(cp.run.split), cp.run.small_card, cp.run.ranges.size());
    return std::min(cap, std::max(tqllm::flashnext::kv_device_rows(tqllm::flashnext::kv_host_keep(kv_keep, world)), cp.rt.kv_plan_rows));
}
struct AttentionState { std::unique_ptr<KvBuf> k, v;
                        std::unique_ptr<Device<__nv_bfloat16>> dense_k, dense_v; int dense_read_cap = 0, dense_alloc_cap = 0;
                        int len = 0; int cap = 0;  // cap: this sequence's K/V positions (0: rt.kv_capacity)
                        std::unique_ptr<tqllm_cuda::QsaIndexer> qsa;  // QSA indexer keys (beyond the indexer budget)
                        std::unique_ptr<Device<float>> ik_saved; };   // tree verify: unpooled indexer keys pending accept_tree
// The BF16 copy of the first rows (quantized K/V) for a K/V buffer that grew to `cap` rows. A copy sized by a smaller buffer ends at
// that buffer's last row, while dense attention reads up to sparse_from. The rows written so far move into a new copy.
inline void grow_dense_kv(AttentionState & a, int cap, int sparse_from, size_t row) {
    if (!a.dense_k || !a.dense_v) return;
    const auto want = tqllm::flashnext::dense_kv_caps(cap, sparse_from);
    if (want.alloc_rows <= a.dense_alloc_cap) return;
    const size_t have = size_t(std::min(a.len, a.dense_alloc_cap)) * row;
    PersistentAlloc keep;
    auto grown = [&](const Device<__nv_bfloat16> & old) {
        auto d = std::make_unique<Device<__nv_bfloat16>>(size_t(want.alloc_rows) * row);
        if (have) ck(cudaMemcpyAsync(d->p, old.p, have * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, nullptr));
        return d;
    };
    auto k = grown(*a.dense_k), v = grown(*a.dense_v);
    ck(cudaStreamSynchronize(nullptr));
    a.dense_k = std::move(k); a.dense_v = std::move(v);
    a.dense_read_cap = want.read_rows; a.dense_alloc_cap = want.alloc_rows;
}
inline int kv_cap(const AttentionState & a, int global) { return a.cap > 0 ? a.cap : global; }
// pre: the row-wise projections of this sequence's rows were done for a whole batch (qkv, z, alpha, beta slices);
// raw_out: write the recurrence output there and stop before the gated norm and the output projection (also batched)
