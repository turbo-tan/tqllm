// DeepSeek-V4.1 target model and DSpark draft layers (`mtp.0..2`) in a Hugging Face / EXL3 checkpoint folder
// (config.json + safetensors shards + optional ngram_embedding.safetensors). Maps the folder directly to the engine's
// "deepseek41" or "dflash" GGUF schema with zero conversion copy on disk: EXL3 matrices -> GGML_X3, routed experts ->
// lazy per-expert make_slice(), Engram hashes derived identically from tokenizer.json, and Engram MXFP8 embeddings
// gathered on demand via pread.
#include "hf_arch.hpp"
#include "ds41_engram_norm.hpp"
#include "os_file.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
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
};

struct NgramTable {
    std::vector<std::unique_ptr<os::ReadFile>> files;
    std::vector<std::string> file_paths;
    std::vector<NgramModule> mods;
    uint64_t head_dim = 0;
    uint64_t scale_cols = 0;
    uint64_t total_rows = 0;

    // Lightweight persistent I/O pool (lazy-started on first parallel gather) so decode/verify Engram
    // random preads run at NVMe queue depth up to 32 instead of serial QD=1 or per-call thread spawns.
    mutable std::mutex run_mu_;
    mutable std::mutex pool_mu_;
    mutable std::condition_variable cv_work_;
    mutable std::condition_variable cv_done_;
    mutable std::vector<std::thread> workers_;
    mutable uint64_t job_gen_ = 0;
    mutable int job_active_ = 0;
    mutable std::atomic<size_t> job_next_{0};
    mutable size_t job_total_ = 0;
    mutable const std::function<void(size_t, uint8_t *, uint8_t *)> * job_fn_ = nullptr;
    mutable std::exception_ptr job_err_;
    mutable bool pool_stop_ = false;
#if defined(__linux__)
    bool has_init_affinity_ = false;
    cpu_set_t init_affinity_{};
#endif

    NgramTable() {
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
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            pool_stop_ = true;
            cv_work_.notify_all();
        }
        for (auto & th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    void ensure_pool() const {
        if (!workers_.empty()) return;
        // Random 4 KiB NVMe Engram reads are I/O-latency bound; deeper queue depth (up to 32 threads)
        // saturates multi-channel NVMe IOPS (~3-4x over 8 threads) without competing on CPU ALU.
        const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
        const size_t n_threads = std::min<size_t>(32, std::max<size_t>(8, hw * 2u));
        const size_t n_bg = n_threads - 1;
        // Pre-allocate every worker's scratch on the owning thread before launching any thread so
        // worker bodies never allocate and startup failures propagate cleanly without dangling threads.
        std::vector<std::vector<uint8_t>> qbufs(n_bg), sbufs(n_bg);
        for (size_t i = 0; i < n_bg; ++i) {
            qbufs[i].resize(static_cast<size_t>(head_dim));
            sbufs[i].resize(static_cast<size_t>(scale_cols));
        }
        pool_stop_ = false;
        workers_.reserve(n_bg);
#if defined(__linux__)
        const bool restore_aff = has_init_affinity_;
        const cpu_set_t init_aff = init_affinity_;
#endif
        try {
            for (size_t i = 0; i < n_bg; ++i) {
#if defined(__linux__)
                workers_.emplace_back([this, restore_aff, init_aff,
                                       qbuf = std::move(qbufs[i]), sbuf = std::move(sbufs[i])]() mutable {
                    if (restore_aff) (void) pthread_setaffinity_np(pthread_self(), sizeof(init_aff), &init_aff);
#else
                workers_.emplace_back([this, qbuf = std::move(qbufs[i]), sbuf = std::move(sbufs[i])]() mutable {
#endif
                    uint64_t seen = 0;
                    for (;;) {
                        std::unique_lock<std::mutex> lk(pool_mu_);
                        cv_work_.wait(lk, [&] { return pool_stop_ || job_gen_ != seen; });
                        if (pool_stop_) return;
                        seen = job_gen_;
                        const size_t total = job_total_;
                        const auto * fn = job_fn_;
                        lk.unlock();
                        std::exception_ptr local_err;
                        for (size_t idx; (idx = job_next_.fetch_add(1, std::memory_order_relaxed)) < total;) {
                            try {
                                (*fn)(idx, qbuf.data(), sbuf.data());
                            } catch (...) {
                                if (!local_err) local_err = std::current_exception();
                            }
                        }
                        lk.lock();
                        if (local_err && !job_err_) job_err_ = local_err;
                        if (--job_active_ == 0) cv_done_.notify_one();
                    }
                });
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(pool_mu_);
                pool_stop_ = true;
            }
            cv_work_.notify_all();
            for (auto & th : workers_) if (th.joinable()) th.join();
            workers_.clear();
            pool_stop_ = false;
            throw;
        }
    }

    void dispatch_io(size_t total, const std::function<void(size_t, uint8_t *, uint8_t *)> & fn) const {
        if (total < 4) {
            std::vector<uint8_t> qbuf(static_cast<size_t>(head_dim)), sbuf(static_cast<size_t>(scale_cols));
            for (size_t i = 0; i < total; ++i) fn(i, qbuf.data(), sbuf.data());
            return;
        }
        std::lock_guard<std::mutex> run_lk(run_mu_);
        // Allocate caller scratch BEFORE publishing work so allocation failure can never unwind past active workers.
        std::vector<uint8_t> qbuf(static_cast<size_t>(head_dim)), sbuf(static_cast<size_t>(scale_cols));
        ensure_pool();
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            job_next_.store(0, std::memory_order_relaxed);
            job_total_ = total;
            job_fn_ = &fn;
            job_err_ = nullptr;
            job_active_ = int(workers_.size());
            ++job_gen_;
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
        cv_work_.notify_all();
        std::exception_ptr main_err;
        for (size_t idx; (idx = job_next_.fetch_add(1, std::memory_order_relaxed)) < total;) {
            try {
                fn(idx, qbuf.data(), sbuf.data());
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

    void decode_row(uint64_t row, uint8_t * qbuf, uint8_t * sbuf, float * dst) const {
        if (row >= total_rows) throw std::runtime_error("hf: DeepSeek-V4.1 ngram row out of range");
        size_t m = 0;
        while (m + 1 < mods.size() && row >= mods[m + 1].start_row) ++m;
        const NgramModule & mod = mods[m];
        const uint64_t local = row - mod.start_row;
        if (files[mod.w_file]->read_direct_at(qbuf, size_t(head_dim), mod.w_begin + local * head_dim) != int64_t(head_dim) ||
            files[mod.s_file]->read_direct_at(sbuf, size_t(scale_cols), mod.s_begin + local * scale_cols) != int64_t(scale_cols))
            throw std::runtime_error("hf: DeepSeek-V4.1 ngram_embedding pread failed or hit EOF");
        const auto & qtab = e4m3_lut();
        const auto & stab = e8m0_lut();
        for (uint64_t g = 0; g < scale_cols; ++g) {
            const float sc = stab[sbuf[g]];
            const uint8_t * qp = qbuf + g * 32;
            float * dp = dst + g * 32;
            for (int j = 0; j < 32; ++j) dp[j] = qtab[qp[j]] * sc;
        }
    }
};

GgufTensor build_engram_table(const HfFolder & h, const std::vector<int> & engram_layers,
                              const std::vector<uint64_t> & layer_row_counts, uint64_t head_dim) {
    if (head_dim == 0 || (head_dim % 32) != 0)
        throw std::runtime_error("hf: DeepSeek-V4.1 engram_head_dim must be a positive multiple of 32");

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
        tab->mods.push_back({row_cursor, wf, sf, w.begin, sc.begin});
        row_cursor += layer_row_counts[i];
    }
    if (row_cursor > std::numeric_limits<uint64_t>::max() / (head_dim * 4u))
        throw std::runtime_error("hf: DeepSeek-V4.1 ngram_embedding byte size overflow");
    tab->total_rows = row_cursor;

    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {head_dim, row_cursor};
    t.bytes = row_cursor * head_dim * 4u;
    t.make = []() -> std::vector<char> {
        throw std::runtime_error("hf: DeepSeek-V4.1 per_layer_token_embd.weight is gathered by row, not read whole");
    };
    t.gather = [tab](const std::vector<uint64_t> & want, float * out) {
        const size_t n = want.size();
        const size_t hd = size_t(tab->head_dim);
        if (n == 0) return;
        if (n == 1) {
            std::vector<uint8_t> qbuf(hd), sbuf(size_t(tab->scale_cols));
            tab->decode_row(want[0], qbuf.data(), sbuf.data(), out);
            return;
        }
        // Sort & deduplicate requests by row index so disk I/O is ordered and never reads a row twice,
        // then dispatch over the persistent I/O pool to keep NVMe queue depth high on decode, verify & prefill.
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
        tab->dispatch_io(groups.size(), [&](size_t g, uint8_t * qbuf, uint8_t * sbuf) {
            const auto [i0, i1] = groups[g];
            float * first = out + order[i0].second * hd;
            tab->decode_row(order[i0].first, qbuf, sbuf, first);
            for (size_t k = i0 + 1; k < i1; ++k)
                std::memcpy(out + order[k].second * hd, first, hd * sizeof(float));
        });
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
void map_ds41_common_layer(const HfFolder & h, std::map<std::string, GgufTensor> & T,
                           const std::string & s, const std::string & d, const Ds41CommonDims & dims,
                           bool router_f32, bool require_uniform_stack) {
    T[d + "attn_norm.weight"] = h.norm(s + "attn_norm.weight", false);
    T[d + "ffn_norm.weight"] = h.norm(s + "ffn_norm.weight", false);
    T[d + "attn_q_a.weight"] = h.matrix(s + "attn.wq_a");
    T[d + "attn_q_a_norm.weight"] = h.norm(s + "attn.q_norm.weight", false);
    T[d + "attn_q_b.weight"] = h.matrix(s + "attn.wq_b");
    T[d + "attn_kv.weight"] = h.matrix(s + "attn.wkv");
    T[d + "attn_kv_a_norm.weight"] = h.norm(s + "attn.kv_norm.weight", false);
    T[d + "attn_sinks.weight"] = h.norm(s + "attn.attn_sink", false);
    if (h.has(s + "attn.wo_a.slice.0.trellis") || h.has(s + "attn.wo_a.slice.0.weight")) {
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
    T[d + "ffn_gate_exps.weight"] = h.stack(g_mods, require_uniform_stack);
    T[d + "ffn_up_exps.weight"] = h.stack(u_mods, require_uniform_stack);
    T[d + "ffn_down_exps.weight"] = h.stack(d_mods, require_uniform_stack);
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
    T["token_embd.weight"] = h.plain("embed.weight");
    T["output_norm.weight"] = h.norm("norm.weight", false);
    T["output.weight"] = h.matrix("head");

    for (int l = 0; l < L; ++l) {
        const std::string s = "layers." + std::to_string(l) + ".";
        const std::string d = "blk." + std::to_string(l) + ".";
        map_ds41_common_layer(h, T, s, d, dims, /*router_f32=*/false, /*require_uniform_stack=*/true);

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
        map_ds41_common_layer(h, T, s, d, dims, /*router_f32=*/true, /*require_uniform_stack=*/false);
    }

    const std::string last = "mtp." + std::to_string(L - 1) + ".";
    T["output_norm.weight"] = h.norm(last + "norm.weight", false);
    T["markov_w1.weight"] = h.matrix(last + "markov_head.markov_w1");
    T["markov_w2.weight"] = h.matrix(last + "markov_head.markov_w2");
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
