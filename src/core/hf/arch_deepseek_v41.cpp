// DeepSeek-V4.1 target model and DSpark draft layers (`mtp.0..2`) in a Hugging Face / EXL3 checkpoint folder
// (config.json + safetensors shards + optional ngram_embedding.safetensors). Maps the folder directly to the engine's
// "deepseek41" or "dflash" GGUF schema with zero conversion copy on disk: EXL3 matrices -> GGML_X3, routed experts ->
// lazy per-expert make_slice(), Engram hashes derived identically from tokenizer.json, and Engram MXFP8 embeddings
// gathered on demand via pread.
#include "hf_arch.hpp"
#include "ds41_engram_norm.hpp"
#include "fitq_codec.hpp"
#include "fitq_v2.hpp"
#include "os_file.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace tqllm {
namespace {

namespace fs = std::filesystem;

int checked_int(double v, const char * name, int lo, int hi) {
    if (!std::isfinite(v) || std::floor(v) != v || v < double(lo) || v > double(hi))
        throw std::runtime_error(std::string("hf: DeepSeek-V4.1 invalid ") + name);
    return int(v);
}

double checked_num(double v, const char * name, bool positive) {
    if (!std::isfinite(v) || (positive && v <= 0.0))
        throw std::runtime_error(std::string("hf: DeepSeek-V4.1 invalid ") + name);
    return v;
}

double opt_num(const HfFolder & h, const char * k, double fallback) {
    const Json * v = h.config().get(k);
    return (v && (v->kind == Json::Number || v->kind == Json::Bool)) ? v->num : fallback;
}

std::vector<int> int_array(const Json & obj, const char * key, bool required, int lo, int hi) {
    const Json * v = obj.get(key);
    if (!v) {
        if (required) throw std::runtime_error(std::string("hf: DeepSeek-V4.1 missing ") + key);
        return {};
    }
    if (v->kind != Json::Array) throw std::runtime_error(std::string("hf: DeepSeek-V4.1 ") + key + " must be an array");
    std::vector<int> out;
    out.reserve(v->arr.size());
    for (const Json & x : v->arr) {
        if (x.kind != Json::Number)
            throw std::runtime_error(std::string("hf: DeepSeek-V4.1 ") + key + " element is not a number");
        out.push_back(checked_int(x.num, key, lo, hi));
    }
    return out;
}

// Elementwise product k_weight * q_weight -> blk.<l>.engram_gate.weight (F32 [H, hc]).
GgufTensor build_engram_gate(const HfFolder & h, const std::string & k_name, const std::string & q_name,
                             uint64_t hc, uint64_t H) {
    if (h.at(k_name).shape != std::vector<uint64_t>{hc, H} || h.at(q_name).shape != std::vector<uint64_t>{hc, H})
        throw std::runtime_error("hf: DeepSeek-V4.1 bad shape for " + k_name + " / " + q_name);
    const GgufTensor kt = h.values(k_name, GGML_F32, {hc, H});
    const GgufTensor qt = h.values(q_name, GGML_F32, {hc, H});
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {H, hc};
    t.bytes = hc * H * 4;
    t.make = [kt, qt] {
        const auto kb = kt.make();
        const auto qb = qt.make();
        std::vector<char> out(kb.size());
        const size_t n = kb.size() / 4;
        for (size_t i = 0; i < n; ++i) {
            float a, b;
            std::memcpy(&a, kb.data() + 4 * i, 4);
            std::memcpy(&b, qb.data() + 4 * i, 4);
            const float v = a * b;
            std::memcpy(out.data() + 4 * i, &v, 4);
        }
        return out;
    };
    return t;
}

const std::array<float, 256> & e4m3_lut() {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> a{};
        for (int b = 0; b < 256; ++b) {
            const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
            const float v = (e == 15 && m == 7) ? NAN
                          : (e == 0 ? (float(m) / 8.0f) * std::ldexp(1.0f, -6)
                                    : (1.0f + float(m) / 8.0f) * std::ldexp(1.0f, e - 7));
            a[size_t(b)] = s ? -v : v;
        }
        return a;
    }();
    return lut;
}

const std::array<float, 256> & e8m0_lut() {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> a{};
        for (int e = 0; e < 256; ++e) a[size_t(e)] = std::ldexp(1.0f, e - 127);
        return a;
    }();
    return lut;
}

struct NgramModule {
    uint64_t start_row = 0;
    size_t w_file = 0;
    size_t s_file = 0;
    uint64_t w_begin = 0;
    uint64_t s_begin = 0;
    uint64_t w_row_bytes = 0;
    uint64_t s_row_bytes = 0;
    uint8_t fitq2_code = 0;
    float fitq2_unit = 0.0f;
};

struct NgramTable {
    struct BatchScratch {
        static constexpr size_t kPage = os::kDirectIoAlign;
        struct PageReq {
            size_t file_idx = 0;
            uint64_t page_off = 0;
            size_t min_need = 0;
        };
        struct RowSpan {
            size_t w_slot = 0;
            size_t w_head = 0;
            size_t s_slot = 0;
            size_t s_head = 0;
        };
        struct RowLoc {
            size_t w_file = 0;
            size_t s_file = 0;
            uint64_t w_off = 0;
            uint64_t s_off = 0;
            size_t mod_idx = 0;
        };
        std::vector<PageReq> pages;
        std::vector<RowSpan> spans;
        std::vector<RowLoc> locs;
        std::vector<os::DirectReadOp> ops;
        std::vector<int64_t> got;
        std::vector<uint8_t> raw_buf;

        uint8_t * aligned_pages(size_t n_pages) {
            const size_t need = n_pages * kPage + kPage;
            if (raw_buf.size() < need) raw_buf.resize(need);
            const uintptr_t p = reinterpret_cast<uintptr_t>(raw_buf.data());
            const size_t pad = (kPage - (p & (kPage - 1u))) & (kPage - 1u);
            return raw_buf.data() + pad;
        }
    };

    std::vector<std::unique_ptr<os::ReadFile>> files;
    std::vector<std::string> file_paths;
    std::vector<NgramModule> mods;
    uint64_t head_dim = 0;
    uint64_t scale_cols = 0;
    uint64_t max_w_row_bytes = 0;
    uint64_t max_s_row_bytes = 0;
    uint64_t total_rows = 0;
    bool is_fitq2_packedrow = false;
    size_t hw_ = 1;
    mutable std::atomic<bool> async_direct_io_{false};
    mutable std::atomic<bool> async_ring_seen_ok_{false};
    mutable std::atomic<size_t> async_ring_cap_{8};
    mutable std::atomic<bool> logged_async_fallback_{false};

    // Lightweight persistent I/O pool (lazy-started on first multi-batch gather, with per-worker wakeups so
    // small verify gathers only wake the active subset of workers). With Linux io_uring + O_DIRECT (QD=64 per
    // worker), up to 8 threads (leaving >=2 cores free on >4-core hosts) saturate NVMe random 4 KiB IOPS across
    // batch boundaries; without async direct I/O, scales up to 32 threads.
    struct WorkerSlot {
        std::mutex mu;
        std::condition_variable cv;
        uint64_t gen = 0;
        bool stop = false;
    };
    mutable std::mutex run_mu_;
    mutable BatchScratch main_sc_;  // guarded by run_mu_; freed in ~NgramTable()
    mutable size_t async_probed_bg_ = 0;  // guarded by run_mu_; count of bg workers probed in order for io_uring
    mutable std::mutex pool_mu_;
    mutable std::condition_variable cv_done_;
    mutable std::vector<std::unique_ptr<WorkerSlot>> slots_;
    mutable std::vector<std::thread> workers_;
    mutable int job_active_ = 0;
    mutable std::atomic<size_t> job_next_{0};
    mutable size_t job_total_ = 0;
    mutable const std::function<void(size_t, BatchScratch &, size_t)> * job_fn_ = nullptr;
    mutable std::exception_ptr job_err_;
#if defined(__linux__)
    bool has_init_affinity_ = false;
    cpu_set_t init_affinity_{};
#endif

    NgramTable() : hw_(std::max<size_t>(1, std::thread::hardware_concurrency())) {
#if defined(__linux__)
        CPU_ZERO(&init_affinity_);
        has_init_affinity_ = (pthread_getaffinity_np(pthread_self(), sizeof(init_affinity_), &init_affinity_) == 0);
#endif
    }

    size_t add_file(const std::string & path) {
        for (size_t i = 0; i < file_paths.size(); ++i)
            if (file_paths[i] == path) return i;
        auto f = std::make_unique<os::ReadFile>(path);
        if (!f->ok()) throw std::runtime_error("hf: cannot open " + path);
        f->advise_random();
        file_paths.push_back(path);
        files.push_back(std::move(f));
        return files.size() - 1;
    }

    ~NgramTable() {
        for (size_t i = 0; i < workers_.size(); ++i) {
            {
                std::lock_guard<std::mutex> lk(slots_[i]->mu);
                slots_[i]->stop = true;
            }
            slots_[i]->cv.notify_one();
        }
        for (auto & th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    size_t pool_threads() const noexcept {
        if (async_direct_io_.load(std::memory_order_acquire)) {
            const size_t max_async = (hw_ > 4u) ? std::min<size_t>(8u, hw_ - 2u) : hw_;
            const size_t ring_cap = std::max<size_t>(1u, async_ring_cap_.load(std::memory_order_acquire));
            return std::min(max_async, ring_cap);
        }
        return std::min<size_t>(32, std::max<size_t>(8, hw_ * 2u));
    }

    void ensure_pool(size_t want_threads) const {
        const size_t want_bg = want_threads > 1 ? want_threads - 1 : 0;
        if (workers_.size() >= want_bg) return;
        const size_t old_bg = workers_.size();
        const size_t add_bg = want_bg - old_bg;
        // Construct per-worker scratch & wakeup slots before launching threads so allocation failures propagate cleanly.
        std::vector<BatchScratch> scratches(add_bg);
        std::vector<std::unique_ptr<WorkerSlot>> new_slots;
        new_slots.reserve(add_bg);
        for (size_t i = 0; i < add_bg; ++i) new_slots.push_back(std::make_unique<WorkerSlot>());
        slots_.reserve(want_bg);
        workers_.reserve(want_bg);
#if defined(__linux__)
        const bool restore_aff = has_init_affinity_;
        const cpu_set_t init_aff = init_affinity_;
#endif
        try {
            for (size_t i = 0; i < add_bg; ++i) {
                WorkerSlot * slot = new_slots[i].get();
                const size_t worker_idx = old_bg + i + 1u;
                slots_.push_back(std::move(new_slots[i]));
#if defined(__linux__)
                workers_.emplace_back([this, slot, worker_idx, restore_aff, init_aff,
                                       sc = std::move(scratches[i])]() mutable {
                    if (restore_aff) (void) pthread_setaffinity_np(pthread_self(), sizeof(init_aff), &init_aff);
#else
                workers_.emplace_back([this, slot, worker_idx, sc = std::move(scratches[i])]() mutable {
#endif
                    uint64_t seen = 0;
                    for (;;) {
                        {
                            std::unique_lock<std::mutex> lk(slot->mu);
                            slot->cv.wait(lk, [&] { return slot->stop || slot->gen != seen; });
                            if (slot->stop) return;
                            seen = slot->gen;
                        }
                        const size_t total = job_total_;
                        const auto * fn = job_fn_;
                        std::exception_ptr local_err;
                        for (size_t idx; (idx = job_next_.fetch_add(1, std::memory_order_relaxed)) < total;) {
                            try {
                                (*fn)(idx, sc, worker_idx);
                            } catch (...) {
                                if (!local_err) local_err = std::current_exception();
                            }
                        }
                        std::lock_guard<std::mutex> lk(pool_mu_);
                        if (local_err && !job_err_) job_err_ = local_err;
                        if (--job_active_ == 0) cv_done_.notify_one();
                    }
                });
            }
        } catch (const std::system_error &) {
            // Respect OS thread limits gracefully: pop any unpaired slot and keep workers already started.
            if (slots_.size() > workers_.size()) slots_.resize(workers_.size());
            return;
        } catch (...) {
            if (slots_.size() > workers_.size()) slots_.resize(workers_.size());
            for (size_t i = 0; i < workers_.size(); ++i) {
                {
                    std::lock_guard<std::mutex> lk(slots_[i]->mu);
                    slots_[i]->stop = true;
                }
                slots_[i]->cv.notify_one();
            }
            for (auto & th : workers_) if (th.joinable()) th.join();
            workers_.clear();
            slots_.clear();
            async_probed_bg_ = 0;
            throw;
        }
    }

    void dispatch_batches(size_t total_batches,
                          const std::function<void(size_t, BatchScratch &, size_t)> & fn) const {
        if (total_batches == 0) return;
        if (total_batches == 1 &&
            (!async_direct_io_.load(std::memory_order_acquire) ||
             async_ring_seen_ok_.load(std::memory_order_acquire))) {
            thread_local BatchScratch sc;
            fn(0, sc, 0);
            return;
        }
        std::lock_guard<std::mutex> run_lk(run_mu_);
        size_t start_batch = 0;
        // Probe io_uring deterministically on worker 0 first, then background workers in strict ascending order
        // (1, 2, ...), so a tight per-process RLIMIT_MEMLOCK ceiling caps `async_ring_cap_` to the exact workers
        // that hold live rings instead of racing and falsely disabling io_uring globally.
        if (async_direct_io_.load(std::memory_order_acquire)) {
            if (!async_ring_seen_ok_.load(std::memory_order_acquire)) {
                fn(start_batch++, main_sc_, 0);
                if (start_batch >= total_batches) return;
            }
            if (async_direct_io_.load(std::memory_order_acquire)) {
                const size_t probe_threads = std::min(pool_threads(), total_batches);
                ensure_pool(probe_threads);
                const size_t target_bg = std::min(workers_.size(), probe_threads > 1 ? (probe_threads - 1u) : 0u);
                while (async_probed_bg_ < target_bg && start_batch < total_batches &&
                       async_direct_io_.load(std::memory_order_acquire) &&
                       async_probed_bg_ + 1u < async_ring_cap_.load(std::memory_order_acquire)) {
                    const size_t w = async_probed_bg_;
                    const size_t b = start_batch++;
                    job_next_.store(b, std::memory_order_relaxed);
                    job_total_ = b + 1u;
                    job_fn_ = &fn;
                    {
                        std::lock_guard<std::mutex> lk(pool_mu_);
                        job_err_ = nullptr;
                        job_active_ = 1;
                    }
                    {
                        std::lock_guard<std::mutex> lk(slots_[w]->mu);
                        ++slots_[w]->gen;
                    }
                    slots_[w]->cv.notify_one();
                    std::exception_ptr probe_err;
                    {
                        std::unique_lock<std::mutex> lk(pool_mu_);
                        cv_done_.wait(lk, [&] { return job_active_ == 0; });
                        job_fn_ = nullptr;
                        probe_err = job_err_;
                        job_err_ = nullptr;
                    }
                    if (probe_err) std::rethrow_exception(probe_err);
                    ++async_probed_bg_;
                }
                if (start_batch >= total_batches) return;
            }
        }
        const size_t rem_batches = total_batches - start_batch;
        const size_t use_threads = std::min(pool_threads(), rem_batches);
        ensure_pool(use_threads);
        const size_t active_bg = std::min(workers_.size(), use_threads > 1 ? (use_threads - 1u) : 0u);
        if (active_bg == 0) {
            for (size_t b = start_batch; b < total_batches; ++b) fn(b, main_sc_, 0);
            return;
        }
        job_next_.store(start_batch, std::memory_order_relaxed);
        job_total_ = total_batches;
        job_fn_ = &fn;
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            job_err_ = nullptr;
            job_active_ = int(active_bg);
        }
        struct JoinGuard {
            const NgramTable * self;
            bool joined = false;
            ~JoinGuard() noexcept {
                if (joined) return;
                self->job_next_.store(self->job_total_, std::memory_order_relaxed);
                std::unique_lock<std::mutex> lk(self->pool_mu_);
                self->cv_done_.wait(lk, [&] { return self->job_active_ == 0; });
                self->job_fn_ = nullptr;
                self->job_err_ = nullptr;
            }
        } join_guard{this, false};
        for (size_t w = 0; w < active_bg; ++w) {
            {
                std::lock_guard<std::mutex> lk(slots_[w]->mu);
                ++slots_[w]->gen;
            }
            slots_[w]->cv.notify_one();
        }
        std::exception_ptr main_err;
        for (size_t idx; (idx = job_next_.fetch_add(1, std::memory_order_relaxed)) < total_batches;) {
            try {
                fn(idx, main_sc_, 0);
            } catch (...) {
                if (!main_err) main_err = std::current_exception();
            }
        }
        std::exception_ptr worker_err;
        {
            std::unique_lock<std::mutex> lk(pool_mu_);
            cv_done_.wait(lk, [&] { return job_active_ == 0; });
            job_fn_ = nullptr;
            worker_err = job_err_;
            job_err_ = nullptr;
            join_guard.joined = true;
        }
        if (main_err) std::rethrow_exception(main_err);
        if (worker_err) std::rethrow_exception(worker_err);
    }

    size_t batch_row_limit() const noexcept {
        constexpr size_t kMaxBatchPages = 512;
        const uint64_t wb = max_w_row_bytes ? max_w_row_bytes : head_dim;
        const uint64_t sb = max_s_row_bytes ? max_s_row_bytes : scale_cols;
        const size_t wp = size_t((wb + BatchScratch::kPage - 1u) / BatchScratch::kPage) + 1u;
        const size_t sp = size_t((sb + BatchScratch::kPage - 1u) / BatchScratch::kPage) + 1u;
        const size_t per_row = std::max<size_t>(1, wp + sp);
        const size_t cap = std::max<size_t>(1, kMaxBatchPages / per_row);
        const size_t target = async_direct_io_.load(std::memory_order_acquire) ? 128u : 16u;
        return std::min(cap, target);
    }

    size_t choose_batch_rows(size_t n_groups) const noexcept {
        const size_t cap = batch_row_limit();
        const size_t n_threads = pool_threads();
        if (n_groups == 0 || n_threads <= 1) return cap;
        if (async_direct_io_.load(std::memory_order_acquire)) {
            // Keep small 1-token decode gathers (<= 32 rows, ~1 ring burst) on the lock-free single-batch path;
            // fan out small verify gathers (33..128 rows) across <=4 rings without waking extra workers;
            // fan out 129..512 rows across all rings, and chunk >512 rows for dynamic work stealing.
            if (n_groups <= 32u) return std::min(cap, n_groups);
            if (n_groups <= 128u) {
                const size_t w = std::min<size_t>(4u, n_threads);
                return std::min(cap, std::max<size_t>(16u, (n_groups + w - 1u) / w));
            }
            if (n_groups <= 512u) {
                return std::min(cap, std::max<size_t>(32u, (n_groups + n_threads - 1u) / n_threads));
            }
            const size_t target_batches = std::max(n_threads * 4u, (n_groups + cap - 1u) / cap);
            return std::min(cap, std::max<size_t>(32u, (n_groups + target_batches - 1u) / target_batches));
        }
        // Without async direct I/O (macOS, Windows, seccomp-blocked io_uring, or non-O_DIRECT filesystems),
        // dispatch fine-grained batches so the thread pool immediately achieves QD=16..32 concurrency on decode/verify.
        if (n_groups < 4u) return std::min(cap, n_groups);
        return std::min(cap, std::max<size_t>(1u, (n_groups + n_threads * 2u - 1u) / (n_threads * 2u)));
    }

    // Read and emit a strictly ascending slice of unique rows [g0, g1) using 4 KiB page deduplication and
    // batched O_DIRECT I/O (Linux io_uring QD=64). Because rows are ascending, consecutive weight pages (Pass 1)
    // and scale pages (Pass 2) share overlapping 4 KiB pages without re-reading while keeping every multi-page
    // straddle contiguous in `sc.raw_buf`. Writes decoded FP32 when `out_f32 != nullptr`, else packed GGML_MXFP8
    // bytes (`head_dim` E4M3 + `scale_cols` E8M0) to `out_raw`. When `sorted_rows != nullptr`, writes directly at
    // slot `g0 + u` (zero-sort fast path for pre-sorted RowCache miss lists); otherwise scatters through `order`/`groups`.
    void emit_groups_batch(const uint64_t * sorted_rows,
                           const std::pair<uint64_t, size_t> * order,
                           const std::pair<size_t, size_t> * groups,
                           size_t g0, size_t g1, float * out_f32, uint8_t * out_raw,
                           BatchScratch & sc, size_t worker_idx) const {
        const size_t n_rows = g1 - g0;
        if (n_rows == 0) return;
        if (!out_f32 && !out_raw) throw std::invalid_argument("hf: DeepSeek-V4.1 ngram gather output buffer is null");
        sc.locs.resize(n_rows);
        sc.spans.resize(n_rows);
        sc.pages.clear();

        size_t m = 0;
        for (size_t u = 0; u < n_rows; ++u) {
            const uint64_t row = sorted_rows ? sorted_rows[g0 + u] : order[groups[g0 + u].first].first;
            if (row >= total_rows) throw std::runtime_error("hf: DeepSeek-V4.1 ngram row out of range");
            while (m + 1 < mods.size() && row >= mods[m + 1].start_row) ++m;
            const NgramModule & mod = mods[m];
            const uint64_t local = row - mod.start_row;
            sc.locs[u] = {mod.w_file, mod.s_file, mod.w_begin + local * mod.w_row_bytes,
                          mod.s_begin + local * mod.s_row_bytes, m};
        }

        auto add_span = [&](size_t file_idx, uint64_t off, uint64_t len, size_t & slot_out, size_t & head_out) {
            constexpr uint64_t kP = BatchScratch::kPage;
            const uint64_t p0 = off & ~(kP - 1u);
            const uint64_t end = off + len;
            const uint64_t p_last = (end - 1u) & ~(kP - 1u);
            head_out = size_t(off - p0);
            size_t first_slot = 0;
            for (uint64_t p = p0; p <= p_last; p += kP) {
                size_t slot = 0;
                if (!sc.pages.empty() && sc.pages.back().file_idx == file_idx && sc.pages.back().page_off == p) {
                    slot = sc.pages.size() - 1;
                } else {
                    slot = sc.pages.size();
                    sc.pages.push_back({file_idx, p, 0});
                }
                if (p == p0) first_slot = slot;
                const size_t need = size_t(std::min<uint64_t>(kP, end - p));
                if (need > sc.pages[slot].min_need) sc.pages[slot].min_need = need;
            }
            slot_out = first_slot;
        };

        for (size_t u = 0; u < n_rows; ++u) {
            const NgramModule & mod = mods[sc.locs[u].mod_idx];
            add_span(sc.locs[u].w_file, sc.locs[u].w_off, mod.w_row_bytes, sc.spans[u].w_slot, sc.spans[u].w_head);
        }
        for (size_t u = 0; u < n_rows; ++u) {
            const NgramModule & mod = mods[sc.locs[u].mod_idx];
            add_span(sc.locs[u].s_file, sc.locs[u].s_off, mod.s_row_bytes, sc.spans[u].s_slot, sc.spans[u].s_head);
        }

        const size_t n_pages = sc.pages.size();
        uint8_t * page_buf = sc.aligned_pages(n_pages);
        sc.got.resize(n_pages);
        if (async_direct_io_.load(std::memory_order_acquire)) {
            sc.ops.resize(n_pages);
            for (size_t i = 0; i < n_pages; ++i) {
                sc.ops[i] = {files[sc.pages[i].file_idx].get(), page_buf + i * BatchScratch::kPage,
                             BatchScratch::kPage, sc.pages[i].page_off};
            }
            bool used_async = false;
            const bool ok = os::read_direct_batch(sc.ops.data(), n_pages, sc.got.data(), &used_async);
            if (n_pages > 0) {
                if (used_async) {
                    async_ring_seen_ok_.store(true, std::memory_order_release);
                } else if (async_ring_seen_ok_.load(std::memory_order_acquire)) {
                    // Per-process ring ceiling (e.g. RLIMIT_MEMLOCK / EMFILE on Linux < 5.12): keep io_uring enabled
                    // for workers that already hold rings, and clamp active pool workers when a background worker
                    // (worker_idx > 0) hits the ceiling.
                    if (worker_idx > 0) {
                        size_t cur = async_ring_cap_.load(std::memory_order_relaxed);
                        while (worker_idx < cur &&
                               !async_ring_cap_.compare_exchange_weak(cur, worker_idx, std::memory_order_release,
                                                                      std::memory_order_relaxed)) {}
                    }
                } else {
                    // io_uring unavailable on this process/filesystem: expand to the wide pread pool.
                    async_direct_io_.store(false, std::memory_order_release);
                    if (!logged_async_fallback_.exchange(true, std::memory_order_relaxed)) {
                        std::fprintf(stderr,
                                     "hf: DeepSeek-V4.1 io_uring direct batch unavailable at runtime; "
                                     "falling back to multi-thread pread pool\n");
                    }
                }
            }
            if (!ok) {
                throw std::runtime_error("hf: DeepSeek-V4.1 ngram_embedding pread failed or hit EOF");
            }
        } else {
            for (size_t i = 0; i < n_pages; ++i) {
                sc.got[i] = files[sc.pages[i].file_idx]->read_direct_at(page_buf + i * BatchScratch::kPage,
                                                                        BatchScratch::kPage, sc.pages[i].page_off);
                if (sc.got[i] < 0) {
                    throw std::runtime_error("hf: DeepSeek-V4.1 ngram_embedding pread failed or hit EOF");
                }
            }
        }
        for (size_t i = 0; i < n_pages; ++i) {
            if (sc.got[i] < 0 || size_t(sc.got[i]) < sc.pages[i].min_need) {
                throw std::runtime_error("hf: DeepSeek-V4.1 ngram_embedding pread failed or hit EOF");
            }
        }

        const size_t hd = size_t(head_dim);
        const size_t sc_cols = size_t(scale_cols);
        if (out_f32) {
            if (is_fitq2_packedrow) {
                for (size_t u = 0; u < n_rows; ++u) {
                    const NgramModule & mod = mods[sc.locs[u].mod_idx];
                    const uint8_t * st_buf = page_buf + sc.spans[u].w_slot * BatchScratch::kPage + sc.spans[u].w_head;
                    const uint8_t * sc_buf = page_buf + sc.spans[u].s_slot * BatchScratch::kPage + sc.spans[u].s_head;
                    float * first = out_f32 + (sorted_rows ? (g0 + u) : order[groups[g0 + u].first].second) * hd;
                    fitq::decode_packedrow_v2(mod.fitq2_code, mod.fitq2_unit,
                                              {sc_buf, size_t(mod.s_row_bytes)},
                                              {st_buf, size_t(mod.w_row_bytes)},
                                              {first, hd});
                    if (!sorted_rows) {
                        const auto [i0, i1] = groups[g0 + u];
                        for (size_t k = i0 + 1; k < i1; ++k) {
                            std::memcpy(out_f32 + order[k].second * hd, first, hd * sizeof(float));
                        }
                    }
                }
            } else {
                const auto & qtab = e4m3_lut();
                const auto & stab = e8m0_lut();
                for (size_t u = 0; u < n_rows; ++u) {
                    const uint8_t * qbuf = page_buf + sc.spans[u].w_slot * BatchScratch::kPage + sc.spans[u].w_head;
                    const uint8_t * sbuf = page_buf + sc.spans[u].s_slot * BatchScratch::kPage + sc.spans[u].s_head;
                    float * first = out_f32 + (sorted_rows ? (g0 + u) : order[groups[g0 + u].first].second) * hd;
                    for (size_t g = 0; g < sc_cols; ++g) {
                        const float sc_f = stab[sbuf[g]];
                        const uint8_t * qp = qbuf + g * 32u;
                        float * dp = first + g * 32u;
                        for (int j = 0; j < 32; ++j) dp[j] = qtab[qp[j]] * sc_f;
                    }
                    if (!sorted_rows) {
                        const auto [i0, i1] = groups[g0 + u];
                        for (size_t k = i0 + 1; k < i1; ++k) {
                            std::memcpy(out_f32 + order[k].second * hd, first, hd * sizeof(float));
                        }
                    }
                }
            }
        } else {
            const size_t row_b = hd + sc_cols;
            for (size_t u = 0; u < n_rows; ++u) {
                const uint8_t * qbuf = page_buf + sc.spans[u].w_slot * BatchScratch::kPage + sc.spans[u].w_head;
                const uint8_t * sbuf = page_buf + sc.spans[u].s_slot * BatchScratch::kPage + sc.spans[u].s_head;
                uint8_t * first = out_raw + (sorted_rows ? (g0 + u) : order[groups[g0 + u].first].second) * row_b;
                std::memcpy(first, qbuf, hd);
                std::memcpy(first + hd, sbuf, sc_cols);
                if (!sorted_rows) {
                    const auto [i0, i1] = groups[g0 + u];
                    for (size_t k = i0 + 1; k < i1; ++k) {
                        std::memcpy(out_raw + order[k].second * row_b, first, row_b);
                    }
                }
            }
        }
    }

    void gather_rows(const std::vector<uint64_t> & want, float * out_f32, uint8_t * out_raw) const {
        const size_t n = want.size();
        if (n == 0) return;
        bool strictly_sorted = true;
        for (size_t i = 1; i < n; ++i) {
            if (want[i] <= want[i - 1]) {
                strictly_sorted = false;
                break;
            }
        }
        if (strictly_sorted) {
            const size_t batch_rows = choose_batch_rows(n);
            const size_t n_batches = (n + batch_rows - 1u) / batch_rows;
            dispatch_batches(n_batches, [&](size_t b, BatchScratch & sc, size_t worker_idx) {
                const size_t g0 = b * batch_rows;
                const size_t g1 = std::min(n, g0 + batch_rows);
                emit_groups_batch(want.data(), nullptr, nullptr, g0, g1, out_f32, out_raw, sc, worker_idx);
            });
            return;
        }
        // Sort & deduplicate requests by row index so disk I/O is ordered, deduplicates shared 4 KiB
        // weight/scale pages, and batches scattered O_DIRECT reads through os::read_direct_batch().
        std::vector<std::pair<uint64_t, size_t>> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = {want[i], i};
        std::sort(order.begin(), order.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        std::vector<std::pair<size_t, size_t>> groups;
        groups.reserve(n);
        for (size_t i = 0; i < n;) {
            size_t j = i + 1;
            while (j < n && order[j].first == order[i].first) ++j;
            groups.emplace_back(i, j);
            i = j;
        }
        const size_t batch_rows = choose_batch_rows(groups.size());
        const size_t n_batches = (groups.size() + batch_rows - 1u) / batch_rows;
        dispatch_batches(n_batches, [&](size_t b, BatchScratch & sc, size_t worker_idx) {
            const size_t g0 = b * batch_rows;
            const size_t g1 = std::min(groups.size(), g0 + batch_rows);
            emit_groups_batch(nullptr, order.data(), groups.data(), g0, g1, out_f32, out_raw, sc, worker_idx);
        });
    }
};

GgufTensor build_engram_table(const HfFolder & h, const std::vector<int> & engram_layers,
                              const std::vector<uint64_t> & layer_row_counts, uint64_t head_dim) {
    if (head_dim == 0 || (head_dim % 32) != 0)
        throw std::runtime_error("hf: DeepSeek-V4.1 engram_head_dim must be a positive multiple of 32");

    if (!engram_layers.empty() &&
        h.has_fitq2_packedrow("layers." + std::to_string(engram_layers[0]) + ".engram.embed")) {
        auto tab = std::make_shared<NgramTable>();
        tab->head_dim = head_dim;
        tab->scale_cols = 2u;
        tab->is_fitq2_packedrow = true;
        uint64_t row_cursor = 0;
        for (size_t i = 0; i < engram_layers.size(); ++i) {
            const std::string mod_name = "layers." + std::to_string(engram_layers[i]) + ".engram.embed";
            const fitq::V2TableParts tp = h.fitq2_packedrow_parts(mod_name);
            if (tp.cols != head_dim || tp.rows < layer_row_counts[i]) {
                throw std::runtime_error("hf: DeepSeek-V4.1 FITQ 2.0 packedrow Engram shape mismatch for " + mod_name);
            }
            if (layer_row_counts[i] > std::numeric_limits<uint64_t>::max() - row_cursor)
                throw std::runtime_error("hf: DeepSeek-V4.1 FITQ 2.0 Engram total rows overflow");
            const uint64_t rw_bytes = uint64_t(fitq2_row_words(tp.code, tp.cols)) * 4u;
            const size_t wf = tab->add_file(tp.data.file);
            const size_t sf = tab->add_file(tp.scale.file);
            tab->mods.push_back({row_cursor, wf, sf, tp.data.begin, tp.scale.begin,
                                 rw_bytes, 2u, tp.code, tp.unit});
            tab->max_w_row_bytes = std::max(tab->max_w_row_bytes, rw_bytes);
            tab->max_s_row_bytes = std::max<uint64_t>(tab->max_s_row_bytes, 2u);
            row_cursor += layer_row_counts[i];
        }
        if (row_cursor > std::numeric_limits<uint64_t>::max() / (head_dim * 4u))
            throw std::runtime_error("hf: DeepSeek-V4.1 FITQ 2.0 Engram byte size overflow");
        tab->total_rows = row_cursor;
        bool all_direct = os::read_direct_batch_available() && !tab->files.empty();
        for (const auto & f : tab->files) {
            if (!f->direct_io_available()) {
                all_direct = false;
                break;
            }
        }
        tab->async_direct_io_.store(all_direct, std::memory_order_release);

        GgufTensor t;
        t.type = GGML_F32;
        t.ne = {head_dim, row_cursor};
        t.bytes = row_cursor * head_dim * 4u;
        t.make = []() -> std::vector<char> {
            throw std::runtime_error("hf: DeepSeek-V4.1 per_layer_token_embd.weight is gathered by row, not read whole");
        };
        t.gather = [tab](const std::vector<uint64_t> & want, float * out) {
            tab->gather_rows(want, out, nullptr);
        };
        return t;
    }

    struct FoundTensor {
        bool ok = false;
        SafeTensor tensor;
    };
    std::vector<FoundTensor> found_w(engram_layers.size()), found_s(engram_layers.size());
    std::vector<std::string> w_names(engram_layers.size()), s_names(engram_layers.size());
    for (size_t i = 0; i < engram_layers.size(); ++i) {
        const std::string p = "layers." + std::to_string(engram_layers[i]) + ".engram.embed.";
        w_names[i] = p + "weight";
        s_names[i] = p + "scale";
        if (h.has(w_names[i])) found_w[i] = {true, h.at(w_names[i])};
        if (h.has(s_names[i])) found_s[i] = {true, h.at(s_names[i])};
    }
    auto all_found = [&]() {
        for (size_t i = 0; i < engram_layers.size(); ++i)
            if (!found_w[i].ok || !found_s[i].ok) return false;
        return true;
    };
    auto absorb_file = [&](const fs::path & path) {
        const auto idx = safetensors_index_file(path);
        for (size_t i = 0; i < engram_layers.size(); ++i) {
            if (!found_w[i].ok) {
                if (const auto it = idx.find(w_names[i]); it != idx.end()) found_w[i] = {true, it->second};
            }
            if (!found_s[i].ok) {
                if (const auto it = idx.find(s_names[i]); it != idx.end()) found_s[i] = {true, it->second};
            }
        }
    };

    const fs::path local_path = h.dir() / "ngram_embedding.safetensors";
    const fs::path shared_path = h.dir().parent_path() / "shared" / "ngram_embedding.safetensors";
    std::error_code ec;
    if (!all_found()) {
        if (fs::is_regular_file(local_path, ec)) absorb_file(local_path);
        else if (fs::is_regular_file(shared_path, ec)) absorb_file(shared_path);
    }
    if (!all_found()) {
        // Fallback for checkpoints whose Engram tables live in separate safetensors shards in the folder
        // (e.g. official 1214 model-00047/00048-of-00048.safetensors symlinked alongside EXL3 shards).
        std::vector<fs::path> extra;
        for (const auto & entry : fs::directory_iterator(h.dir(), ec)) {
            if (ec) break;
            const fs::path p = entry.path();
            if (p.extension() != ".safetensors") continue;
            if (p.filename() == "ngram_embedding.safetensors") continue;
            std::error_code fec;
            if (!fs::is_regular_file(p, fec)) continue;
            extra.push_back(p);
        }
        // Check reverse-lexicographically so high-numbered Engram shards (e.g. 00047/00048) match first.
        std::sort(extra.begin(), extra.end(), std::greater<fs::path>());
        for (const fs::path & p : extra) {
            absorb_file(p);
            if (all_found()) break;
        }
    }
    if (!all_found()) {
        throw std::runtime_error("hf: DeepSeek-V4.1 missing Engram embed tables (checked model index, " +
                                 local_path.string() + ", " + shared_path.string() + ", and *.safetensors in " +
                                 h.dir().string() + ")");
    }

    auto tab = std::make_shared<NgramTable>();
    tab->head_dim = head_dim;
    tab->scale_cols = head_dim / 32;
    uint64_t row_cursor = 0;
    for (size_t i = 0; i < engram_layers.size(); ++i) {
        const std::string p = "layers." + std::to_string(engram_layers[i]) + ".engram.embed.";
        const SafeTensor & w = found_w[i].tensor;
        const SafeTensor & sc = found_s[i].tensor;
        if (w.dtype != "F8_E4M3" || (sc.dtype != "F8_E8M0" && sc.dtype != "U8"))
            throw std::runtime_error("hf: DeepSeek-V4.1 unexpected ngram_embedding dtype for " + p);
        if (w.shape.size() != 2 || w.shape[1] != head_dim || w.shape[0] < layer_row_counts[i] ||
            sc.shape.size() != 2 || sc.shape[0] != w.shape[0] || sc.shape[1] != tab->scale_cols ||
            w.shape[0] > std::numeric_limits<uint64_t>::max() / head_dim ||
            w.bytes != w.shape[0] * head_dim ||
            sc.shape[0] > std::numeric_limits<uint64_t>::max() / tab->scale_cols ||
            sc.bytes != sc.shape[0] * tab->scale_cols) {
            throw std::runtime_error("hf: DeepSeek-V4.1 ngram_embedding shape/size mismatch for " + p);
        }
        // Advance logical row_cursor by layer_row_counts[i] (matching ple.head_offsets), ignoring any trailing
        // shard padding beyond layer_row_counts[i] so subsequent modules map to their exact logical row range.
        if (layer_row_counts[i] > std::numeric_limits<uint64_t>::max() - row_cursor)
            throw std::runtime_error("hf: DeepSeek-V4.1 ngram_embedding total rows overflow");
        const size_t wf = tab->add_file(w.file);
        const size_t sf = tab->add_file(sc.file);
        tab->mods.push_back({row_cursor, wf, sf, w.begin, sc.begin, head_dim, tab->scale_cols, 0u, 0.0f});
        tab->max_w_row_bytes = std::max(tab->max_w_row_bytes, head_dim);
        tab->max_s_row_bytes = std::max(tab->max_s_row_bytes, tab->scale_cols);
        row_cursor += layer_row_counts[i];
    }
    if (row_cursor > std::numeric_limits<uint64_t>::max() / (head_dim * 4u))
        throw std::runtime_error("hf: DeepSeek-V4.1 ngram_embedding byte size overflow");
    tab->total_rows = row_cursor;
    bool all_direct = os::read_direct_batch_available() && !tab->files.empty();
    for (const auto & f : tab->files) {
        if (!f->direct_io_available()) {
            all_direct = false;
            break;
        }
    }
    tab->async_direct_io_.store(all_direct, std::memory_order_release);

    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {head_dim, row_cursor};
    t.bytes = row_cursor * head_dim * 4u;
    t.make = []() -> std::vector<char> {
        throw std::runtime_error("hf: DeepSeek-V4.1 per_layer_token_embd.weight is gathered by row, not read whole");
    };
    t.gather = [tab](const std::vector<uint64_t> & want, float * out) {
        tab->gather_rows(want, out, nullptr);
    };
    t.gather_raw_type = GGML_MXFP8;
    t.gather_raw = [tab](const std::vector<uint64_t> & want, uint8_t * out) {
        tab->gather_rows(want, nullptr, out);
    };
    return t;
}

struct Ds41CommonDims {
    int L = 0, H = 0, nh = 0, nkv = 0, D = 0, rd = 0, qr = 0, og = 0, orank = 0;
    int swa = 0, hc = 0, hc_iters = 0, E = 0, K = 0, n_sh = 0, F = 0;
    double swiglu_lim = 10.0;
};

// Shared metadata mapping for both DeepSeek-V4.1 target ("deepseek41.") and DSpark ("dflash.").
Ds41CommonDims map_ds41_common_kv(const HfFolder & h, GgufFile & f, const std::string & prefix,
                                  int L, int E, int K) {
    Ds41CommonDims d;
    d.L = L;
    d.H = checked_int(h.num("hidden_size"), "hidden_size", 1, 131072);
    d.nh = checked_int(h.num("num_attention_heads"), "num_attention_heads", 1, 1024);
    d.nkv = checked_int(opt_num(h, "num_key_value_heads", 1), "num_key_value_heads", 1, 1);
    d.D = checked_int(h.num("head_dim"), "head_dim", 1, 4096);
    d.rd = checked_int(h.num("qk_rope_head_dim"), "qk_rope_head_dim", 2, d.D);
    d.qr = checked_int(h.num("q_lora_rank"), "q_lora_rank", 1, 65536);
    d.og = checked_int(h.num("o_groups"), "o_groups", 1, 256);
    d.orank = checked_int(h.num("o_lora_rank"), "o_lora_rank", 1, 65536);
    d.swa = checked_int(h.num("sliding_window"), "sliding_window", 1, 1048576);
    d.hc = checked_int(opt_num(h, "hc_mult", 4), "hc_mult", 1, 16);
    d.hc_iters = checked_int(opt_num(h, "hc_sinkhorn_iters", 20), "hc_sinkhorn_iters", 1, 1000);
    d.E = E;
    d.K = K;
    d.n_sh = checked_int(opt_num(h, "n_shared_experts", 1), "n_shared_experts", 0, 64);
    d.F = checked_int(h.num("moe_intermediate_size"), "moe_intermediate_size", 1, 131072);
    d.swiglu_lim = checked_num(opt_num(h, "swiglu_limit", 10.0), "swiglu_limit", true);

    auto key = [&](const std::string & k, double v) { f.kv[prefix + k].num = v; };
    key("block_count", d.L);
    key("context_length", checked_num(opt_num(h, "max_position_embeddings", 1048576), "max_position_embeddings", true));
    key("embedding_length", d.H);
    key("attention.head_count", d.nh);
    key("attention.head_count_kv", d.nkv);
    key("attention.key_length", d.D);
    key("attention.value_length", d.D);
    key("rope.dimension_count", d.rd);
    key("rope.freq_base", checked_num(h.num("rope_theta"), "rope_theta", true));
    key("attention.layer_norm_rms_epsilon", checked_num(h.num("rms_norm_eps"), "rms_norm_eps", true));
    key("attention.q_lora_rank", d.qr);
    key("attention.sliding_window", d.swa);
    key("attention.output_group_count", d.og);
    key("attention.output_lora_rank", d.orank);
    key("hyper_connection.count", d.hc);
    key("hyper_connection.sinkhorn_iterations", d.hc_iters);
    key("hyper_connection.epsilon", checked_num(opt_num(h, "hc_eps", 1e-6), "hc_eps", true));
    key("expert_count", d.E);
    key("expert_used_count", d.K);
    key("expert_shared_count", d.n_sh);
    key("expert_feed_forward_length", d.F);
    key("expert_gating_func", 4);
    key("expert_weights_scale", checked_num(opt_num(h, "routed_scaling_factor", 1.5), "routed_scaling_factor", false));
    key("expert_weights_norm", opt_num(h, "norm_topk_prob", 1) != 0 ? 1.0 : 0.0);
    f.kv[prefix + "swiglu_clamp_exp"].arr.assign(size_t(d.L), d.swiglu_lim);
    f.kv[prefix + "swiglu_clamp_shexp"].arr.assign(size_t(d.L), d.swiglu_lim);
    return d;
}

// Shared per-layer tensor mapping for DeepSeek-V4.1 target layers (`layers.<l>.`) and DSpark layers (`mtp.<l>.`).
void map_ds41_common_layer(const HfFolder & h, GgufFile & f,
                           const std::string & s, const std::string & d, const Ds41CommonDims & dims,
                           bool router_f32, bool require_uniform_stack) {
    auto & T = f.tensors;
    T[d + "attn_norm.weight"] = h.norm(s + "attn_norm.weight", false);
    T[d + "ffn_norm.weight"] = h.norm(s + "ffn_norm.weight", false);
    T[d + "attn_q_a.weight"] = h.matrix(s + "attn.wq_a");
    T[d + "attn_q_a_norm.weight"] = h.norm(s + "attn.q_norm.weight", false);
    T[d + "attn_q_b.weight"] = h.matrix(s + "attn.wq_b");
    T[d + "attn_kv.weight"] = h.matrix(s + "attn.wkv");
    T[d + "attn_kv_a_norm.weight"] = h.norm(s + "attn.kv_norm.weight", false);
    T[d + "attn_sinks.weight"] = h.norm(s + "attn.attn_sink", false);
    if (h.has(s + "attn.wo_a.slice.0.trellis") || h.has(s + "attn.wo_a.slice.0.weight") ||
        h.has_fitq2_packed(s + "attn.wo_a.slice.0") || h.has_fitq2_plain8(s + "attn.wo_a.slice.0")) {
        for (int g = 0; g < dims.og; ++g)
            T[d + "attn_output_a.slice." + std::to_string(g) + ".weight"] =
                h.matrix(s + "attn.wo_a.slice." + std::to_string(g));
    } else {
        T[d + "attn_output_a.weight"] = h.matrix(s + "attn.wo_a");
    }
    T[d + "attn_output_b.weight"] = h.matrix(s + "attn.wo_b");

    T[d + "hc_attn_fn.weight"] = h.plain(s + "hc_attn_fn");
    T[d + "hc_attn_base.weight"] = h.norm(s + "hc_attn_base", false);
    T[d + "hc_attn_scale.weight"] = h.norm(s + "hc_attn_scale", false);
    T[d + "hc_ffn_fn.weight"] = h.plain(s + "hc_ffn_fn");
    T[d + "hc_ffn_base.weight"] = h.norm(s + "hc_ffn_base", false);
    T[d + "hc_ffn_scale.weight"] = h.norm(s + "hc_ffn_scale", false);

    T[d + "ffn_gate_inp.weight"] = router_f32
        ? h.values(s + "ffn.gate.weight", GGML_F32, {uint64_t(dims.E), uint64_t(dims.H)})
        : h.matrix(s + "ffn.gate");
    T[d + "exp_probs_b.bias"] = h.norm(s + "ffn.gate.bias", false);
    if (dims.n_sh > 0) {
        T[d + "ffn_gate_shexp.weight"] = h.matrix(s + "ffn.shared_experts.w1");
        T[d + "ffn_up_shexp.weight"] = h.matrix(s + "ffn.shared_experts.w3");
        T[d + "ffn_down_shexp.weight"] = h.matrix(s + "ffn.shared_experts.w2");
    }
    if (h.has_fitq2_packed(s + "ffn.experts.0.gate_up")) {
        std::vector<std::string> gu_mods, dn_mods;
        gu_mods.reserve(size_t(dims.E));
        dn_mods.reserve(size_t(dims.E));
        for (int e = 0; e < dims.E; ++e) {
            const std::string ep = s + "ffn.experts." + std::to_string(e) + ".";
            gu_mods.push_back(ep + "gate_up");
            dn_mods.push_back(ep + "down");
        }
        std::vector<char> shared_in;
        h.fitq2_gate_up_pair(gu_mods, uint32_t(dims.F), T[d + "ffn_gate_exps.weight"], T[d + "ffn_up_exps.weight"],
                             &shared_in);
        T[d + "ffn_down_exps.weight"] = h.fitq2_stack(dn_mods);
        if (!shared_in.empty()) {
            GgufValue & v = f.kv["tqllm.a8." + d + "gate_input"];
            v.num = 7.0;
            v.str.assign(shared_in.begin(), shared_in.end());
        }
    } else {
        std::vector<std::string> g_mods, u_mods, d_mods;
        g_mods.reserve(size_t(dims.E));
        u_mods.reserve(size_t(dims.E));
        d_mods.reserve(size_t(dims.E));
        for (int e = 0; e < dims.E; ++e) {
            const std::string ep = s + "ffn.experts." + std::to_string(e) + ".";
            g_mods.push_back(ep + "w1");
            u_mods.push_back(ep + "w3");
            d_mods.push_back(ep + "w2");
        }
        if (h.has_fitq2_packed(g_mods[0])) {
            std::vector<char> shared_g, shared_u;
            T[d + "ffn_gate_exps.weight"] = h.fitq2_stack(g_mods, &shared_g);
            T[d + "ffn_up_exps.weight"] = h.fitq2_stack(u_mods, &shared_u);
            T[d + "ffn_down_exps.weight"] = h.fitq2_stack(d_mods);
            if (!shared_g.empty() && shared_g == shared_u) {
                GgufValue & v = f.kv["tqllm.a8." + d + "gate_input"];
                v.num = 7.0;
                v.str.assign(shared_g.begin(), shared_g.end());
            }
        } else if (h.has(g_mods[0] + ".trellis")) {
            T[d + "ffn_gate_exps.weight"] = h.stack(g_mods, require_uniform_stack);
            T[d + "ffn_up_exps.weight"] = h.stack(u_mods, require_uniform_stack);
            T[d + "ffn_down_exps.weight"] = h.stack(d_mods, require_uniform_stack);
        } else {
            T[d + "ffn_gate_exps.weight"] = h.plain_stack(g_mods);
            T[d + "ffn_up_exps.weight"] = h.plain_stack(u_mods);
            T[d + "ffn_down_exps.weight"] = h.plain_stack(d_mods);
        }
    }
}

}  // namespace

void hf_map_ds41(const HfFolder & h, GgufFile & f) {
    const std::string A = "deepseek41.";
    auto key = [&](const std::string & k, double v) { f.kv[A + k].num = v; };

    const int L = checked_int(h.num("num_hidden_layers"), "num_hidden_layers", 1, 256);
    const int V = checked_int(h.num("vocab_size"), "vocab_size", 1, 4194304);
    const int E = checked_int(h.num("n_routed_experts"), "n_routed_experts", 1, 1024);
    const int K = checked_int(h.num("num_experts_per_tok"), "num_experts_per_tok", 1, E);

    f.kv["general.name"].str = "DeepSeek-V4.1";
    const Ds41CommonDims dims = map_ds41_common_kv(h, f, A, L, E, K);

    const int idx_h = checked_int(h.num("index_n_heads"), "index_n_heads", 1, 1024);
    const int idx_d = checked_int(h.num("index_head_dim"), "index_head_dim", 2, 4096);
    const int idx_topk = checked_int(h.num("index_topk"), "index_topk", 1, 65536);
    const int cand_src = checked_int(opt_num(h, "candidate_source_layer_id", -1), "candidate_source_layer_id", -1, L - 1);
    const int cand_blocks = checked_int(opt_num(h, "candidate_topk_blocks", 0), "candidate_topk_blocks", 0, 1048576);
    const int cand_bsize = checked_int(opt_num(h, "candidate_block_size", 0), "candidate_block_size", 0, 1024);

    key("attention.compress_rope_freq_base", checked_num(opt_num(h, "compress_rope_theta", 160000.0), "compress_rope_theta", true));
    key("attention.indexer.head_count", idx_h);
    key("attention.indexer.key_length", idx_d);
    key("attention.indexer.top_k", idx_topk);
    if (cand_src >= 0) {
        key("attention.indexer.candidate_source_layer", cand_src);
        key("attention.indexer.candidate_top_k_blocks", cand_blocks);
        key("attention.indexer.candidate_block_size", cand_bsize);
    }

    if (const Json * rs = h.section("rope_scaling")) {
        if (const Json * rt = rs->get("rope_type"); rt && rt->kind == Json::String)
            f.kv[A + "rope.scaling.type"].str = rt->str;
        if (const Json * v = rs->get("factor"); v && v->kind == Json::Number)
            key("rope.scaling.factor", checked_num(v->num, "rope_scaling.factor", true));
        if (const Json * v = rs->get("original_max_position_embeddings"); v && v->kind == Json::Number)
            key("rope.scaling.original_context_length", checked_int(v->num, "rope_scaling.original_max_position_embeddings", 1, 1048576));
        if (const Json * v = rs->get("beta_fast"); v && v->kind == Json::Number)
            key("rope.scaling.yarn_beta_fast", checked_num(v->num, "rope_scaling.beta_fast", true));
        if (const Json * v = rs->get("beta_slow"); v && v->kind == Json::Number)
            key("rope.scaling.yarn_beta_slow", checked_num(v->num, "rope_scaling.beta_slow", true));
    }

    const auto raw_ratios = int_array(h.config(), "compress_ratios", true, 0, 2);
    if (int(raw_ratios.size()) < L)
        throw std::runtime_error("hf: DeepSeek-V4.1 compress_ratios shorter than num_hidden_layers");
    std::vector<int> ratios(raw_ratios.begin(), raw_ratios.begin() + L);
    auto set_iarr = [&](const std::string & k, const std::vector<int> & vals) {
        auto & a = f.kv[A + k].arr;
        a.clear();
        a.reserve(vals.size());
        for (int x : vals) a.push_back(double(x));
    };
    set_iarr("attention.compress_ratios", ratios);
    const auto kv_sources = int_array(h.config(), "kv_source_layer_ids", true, 0, L - 1);
    const auto idx_sources = int_array(h.config(), "index_source_layer_ids", true, 0, L - 1);
    set_iarr("attention.kv_source_layers", kv_sources);
    set_iarr("attention.indexer.source_layers", idx_sources);

    // Tokenizer first so Engram compressed token_map derives from the exact same tokens/added_tokens table.
    h.tokenizer(f, "joyai-llm", uint64_t(V));
    auto fallback_id = [&](const char * hf_key, const char * gguf_key) {
        if (f.kv.count(gguf_key)) return;
        const Json * v = h.config().get(hf_key);
        if (!v) v = h.root().get(hf_key);
        if (!v) return;
        if (v->kind == Json::Array && !v->arr.empty()) v = &v->arr.front();
        if (v->kind == Json::Number) f.kv[gguf_key].num = double(checked_int(v->num, hf_key, 0, V - 1));
    };
    fallback_id("bos_token_id", "tokenizer.ggml.bos_token_id");
    fallback_id("eos_token_id", "tokenizer.ggml.eos_token_id");
    fallback_id("pad_token_id", "tokenizer.ggml.padding_token_id");

    // Optional Engram (PLE combined-table dialect).
    const auto engram_layers = int_array(h.config(), "engram_layer_ids", false, 0, L - 1);
    for (size_t i = 1; i < engram_layers.size(); ++i) {
        if (engram_layers[i] <= engram_layers[i - 1])
            throw std::runtime_error("hf: DeepSeek-V4.1 engram_layer_ids must be strictly increasing");
    }
    auto & T = f.tensors;
    if (!engram_layers.empty()) {
        const int ngram = checked_int(h.num("engram_max_ngram_size"), "engram_max_ngram_size", 2, 16);
        const int nheads = checked_int(h.num("engram_n_heads"), "engram_n_heads", 1, 64);
        const int edim = checked_int(h.num("engram_head_dim"), "engram_head_dim", 32, 4096);
        const int pad_id = checked_int(h.num("engram_pad_token_id"), "engram_pad_token_id", 0, V - 1);
        const uint64_t base_vocab = uint64_t(checked_int(h.num("engram_vocab_size"), "engram_vocab_size", 1, 1000000000));
        const int cols = (ngram - 1) * nheads;

        const auto & toks = f.kv.at("tokenizer.ggml.tokens").strs;
        const auto & types = f.kv.at("tokenizer.ggml.token_type").arr;
        std::vector<uint8_t> is_added(toks.size(), 0);
        for (size_t i = 0; i < toks.size(); ++i)
            is_added[i] = (types[i] == 3.0 || types[i] == 4.0) ? 1u : 0u;
        int32_t unique_vocab = 0;
        const auto token_map = ds41_build_engram_token_map(toks, is_added, unique_vocab);
        if (const Json * ev = h.config().get("engram_compressed_vocab_size"); ev && ev->kind == Json::Number) {
            const int expected = checked_int(ev->num, "engram_compressed_vocab_size", 1, V);
            if (unique_vocab != expected) {
                throw std::runtime_error("hf: DeepSeek-V4.1 Engram compressed vocab mismatch (derived " +
                                         std::to_string(unique_vocab) + ", config expects " + std::to_string(expected) + ")");
            }
        }

        const size_t total_heads = engram_layers.size() * size_t(cols);
        const auto primes = ds41_engram_head_primes(base_vocab, total_heads);
        std::vector<uint64_t> offsets(total_heads, 0);
        std::vector<uint64_t> layer_rows(engram_layers.size(), 0);
        uint64_t off = 0;
        for (size_t m = 0; m < engram_layers.size(); ++m) {
            uint64_t sum = 0;
            for (int c = 0; c < cols; ++c) {
                const size_t idx = m * size_t(cols) + size_t(c);
                offsets[idx] = off;
                off += primes[idx];
                sum += primes[idx];
            }
            layer_rows[m] = sum;
        }
        std::vector<uint64_t> multipliers;
        multipliers.reserve(engram_layers.size() * size_t(ngram));
        for (int lid : engram_layers) {
            const auto ms = ds41_engram_layer_multipliers(lid, ngram, int64_t(unique_vocab));
            multipliers.insert(multipliers.end(), ms.begin(), ms.end());
        }

        set_iarr("ple.layers", engram_layers);
        key("ple.ngram_size", ngram);
        key("ple.heads_per_ngram", nheads);
        key("embedding_length_per_layer_input", edim);
        key("engram.pad_token_id", pad_id);
        key("engram.vocab_size", double(base_vocab));
        key("engram.compressed_vocab_size", double(unique_vocab));
        auto & tm_arr = f.kv[A + "engram.token_map"].arr;
        tm_arr.reserve(token_map.size());
        for (int32_t id : token_map) tm_arr.push_back(double(id));
        f.kv[A + "ple.layer_multipliers"].uarr = std::move(multipliers);
        f.kv[A + "ple.head_offsets"].uarr = std::move(offsets);
        f.kv[A + "ple.head_vocab_sizes"].uarr = std::move(primes);

        T["per_layer_token_embd.weight"] = build_engram_table(h, engram_layers, layer_rows, uint64_t(edim));
    }

    auto has_id = [](const std::vector<int> & v, int x) {
        return std::find(v.begin(), v.end(), x) != v.end();
    };

    // Global tensors (DeepSeek-V4.1 HF checkpoints use top-level embed.weight / norm.weight / head.*).
    T["token_embd.weight"] = h.has_fitq2_int8row("embed") ? h.fitq2_int8row("embed") : h.plain("embed.weight");
    T["output_norm.weight"] = h.norm("norm.weight", false);
    T["output.weight"] = h.matrix("head");

    for (int l = 0; l < L; ++l) {
        const std::string s = "layers." + std::to_string(l) + ".";
        const std::string d = "blk." + std::to_string(l) + ".";
        map_ds41_common_layer(h, f, s, d, dims, /*router_f32=*/false, /*require_uniform_stack=*/true);

        if (has_id(kv_sources, l)) {
            T[d + "attn_compressor_kv.weight"] = h.matrix(s + "attn.compressor.wkv");
            T[d + "attn_compressor_norm.weight"] = h.norm(s + "attn.compressor.norm.weight", false);
            if (ratios[size_t(l)] > 1)
                T[d + "attn_compressor_gate.weight"] = h.matrix(s + "attn.compressor.wgate");
            T[d + "indexer.attn_k.weight"] = h.matrix(s + "attn.indexer.wk");
            T[d + "indexer.k_norm.weight"] = h.norm(s + "attn.indexer.k_norm.weight", false);
        }
        if (has_id(idx_sources, l)) {
            T[d + "indexer.attn_q_b.weight"] = h.matrix(s + "attn.indexer.wq_b");
            T[d + "indexer.proj.weight"] = h.matrix(s + "attn.indexer.weights_proj");
        }
        if (has_id(engram_layers, l)) {
            T[d + "engram_kv.weight"] = h.matrix(s + "engram.wkv");
            T[d + "engram_gate.weight"] = build_engram_gate(h, s + "engram.k_weight", s + "engram.q_weight",
                                                            uint64_t(dims.hc), uint64_t(dims.H));
        }
    }
}

void hf_map_ds41_dspark(const HfFolder & h, GgufFile & f) {
    const std::string A = "dflash.";
    auto key = [&](const std::string & k, double v) { f.kv[A + k].num = v; };

    const int L = checked_int(opt_num(h, "num_nextn_predict_layers", 0), "num_nextn_predict_layers", 1, 64);
    const int E = checked_int(h.num("dspark_n_routed_experts"), "dspark_n_routed_experts", 1, 1024);
    const int K = checked_int(h.num("dspark_num_experts_per_tok"), "dspark_num_experts_per_tok", 1, E);
    const int markov_rank = checked_int(h.num("dspark_markov_rank"), "dspark_markov_rank", 1, 65536);

    f.kv["general.architecture"].str = "dflash";
    f.kv["general.name"].str = "DeepSeek-V4.1 DSpark draft";
    const Ds41CommonDims dims = map_ds41_common_kv(h, f, A, L, E, K);
    key("feed_forward_length", dims.F);
    key("hyper_connection.single_pass", 1);
    key("block_size", checked_int(h.num("dspark_block_size"), "dspark_block_size", 2, 64));
    key("sample_from_anchor", 1);
    key("has_confidence_head", 1);
    f.kv["tokenizer.ggml.mask_token_id"].num = double(checked_int(h.num("dspark_noise_token_id"),
                                                                  "dspark_noise_token_id", 0, 4194304));
    f.kv[A + "attention.compress_ratios"].arr.assign(size_t(L), 0.0);

    const auto target_layers = int_array(h.config(), "dspark_target_layer_ids", true, 0, 256);
    if (target_layers.empty())
        throw std::runtime_error("hf: DeepSeek-V4.1 DSpark config has no dspark_target_layer_ids");
    auto & tarr = f.kv[A + "target_layers"].arr;
    tarr.clear();
    tarr.reserve(target_layers.size());
    for (int id : target_layers) tarr.push_back(double(id));

    auto & T = f.tensors;
    T["fc.weight"] = h.matrix("mtp.0.main_proj");
    T["enc.output_norm.weight"] = h.norm("mtp.0.main_norm.weight", false);

    for (int l = 0; l < L; ++l) {
        const std::string s = "mtp." + std::to_string(l) + ".";
        const std::string d = "blk." + std::to_string(l) + ".";
        map_ds41_common_layer(h, f, s, d, dims, /*router_f32=*/true, /*require_uniform_stack=*/false);
    }

    const std::string last = "mtp." + std::to_string(L - 1) + ".";
    T["output_norm.weight"] = h.norm(last + "norm.weight", false);
    const std::string mw1_mod = (h.has(last + "markov_head.markov_w1.weight") ||
                                 h.has(last + "markov_head.markov_w1.trellis") ||
                                 h.has_fitq2_packed(last + "markov_head.markov_w1") ||
                                 h.has_fitq2_plain8(last + "markov_head.markov_w1"))
                                    ? (last + "markov_head.markov_w1")
                                    : (last + "markov_head.embed");
    const std::string mw2_mod = (h.has(last + "markov_head.markov_w2.weight") ||
                                 h.has(last + "markov_head.markov_w2.trellis") ||
                                 h.has_fitq2_packed(last + "markov_head.markov_w2") ||
                                 h.has_fitq2_plain8(last + "markov_head.markov_w2"))
                                    ? (last + "markov_head.markov_w2")
                                    : (last + "markov_head.head");
    T["markov_w1.weight"] = h.matrix(mw1_mod);
    T["markov_w2.weight"] = h.matrix(mw2_mod);
    if (h.has(last + "confidence_head.proj.weight")) {
        T["conf_proj.weight"] = h.values(last + "confidence_head.proj.weight", GGML_F32,
                                         {1u, uint64_t(dims.H + markov_rank)});
    }
}

GgufFile hf_open_ds41_dspark(const std::string & path) {
    const HfFolder h(path);
    const std::string arch = h.architecture();
    if (arch != "DeepseekV41ForCausalLM")
        throw std::runtime_error("hf: expected DeepseekV41ForCausalLM DSpark folder, got '" + arch + "' (" + path + ")");
    GgufFile f;
    f.path = path;
    hf_map_ds41_dspark(h, f);
    return f;
}

}  // namespace tqllm
