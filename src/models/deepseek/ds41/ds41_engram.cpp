#include "ds41_engram.hpp"
#include "cpu_pool.hpp"
#include "dequant.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace tqllm {
namespace {

constexpr size_t kRowChunk = 32768u;
constexpr size_t kChunkScratchBytes = size_t(16) << 20;
constexpr size_t kParallelDecodeMinRows = 512u;
constexpr size_t kCompactMetaPerSlot = sizeof(int64_t) + sizeof(int32_t) + sizeof(uint8_t);

size_t bounded_row_chunk(size_t total_rows, size_t row_bytes) noexcept {
    const size_t by_bytes = kChunkScratchBytes / std::max<size_t>(1u, row_bytes);
    const size_t cap = std::clamp<size_t>(by_bytes, 256u, kRowChunk);
    return std::min(total_rows, cap);
}

void read_exact(const os::ReadFile & file, void * dst, size_t n, uint64_t off) {
    if (file.read_at(dst, n, off) != int64_t(n))
        throw std::runtime_error("ds41: positioned read failed or hit EOF");
}

inline float round_bf16(float x) noexcept {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return x;  // preserve NaN
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float y;
    std::memcpy(&y, &u, sizeof(y));
    return y;
}

void round_bf16_buf(float * dst, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) dst[i] = round_bf16(dst[i]);
}

const std::array<float, 256> & mxfp8_e4m3_lut() noexcept {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> a{};
        for (int b = 0; b < 256; ++b) a[size_t(b)] = e4m3_to_float(uint8_t(b));
        return a;
    }();
    return lut;
}

const std::array<float, 256> & mxfp8_e8m0_lut() noexcept {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> a{};
        for (int e = 0; e < 256; ++e) a[size_t(e)] = std::ldexp(1.0f, e - 127);
        return a;
    }();
    return lut;
}

template <bool Interleaved, bool Bf16>
void decode_mxfp8_row(const uint8_t * raw, size_t cols, float * dst) noexcept {
    const auto & qtab = mxfp8_e4m3_lut();
    const auto & stab = mxfp8_e8m0_lut();
    const size_t sc_cols = cols / 32u;
    for (size_t g = 0; g < sc_cols; ++g) {
        const float sc = Interleaved ? stab[raw[g * 33u]] : stab[raw[cols + g]];
        const uint8_t * qp = Interleaved ? (raw + g * 33u + 1u) : (raw + g * 32u);
        float * op = dst + g * 32u;
        for (int j = 0; j < 32; ++j) {
            const float v = qtab[qp[j]] * sc;
            op[j] = Bf16 ? round_bf16(v) : v;
        }
    }
}

void decode_compact_row(uint32_t raw_type, uint64_t raw_row_bytes, const uint8_t * raw, size_t cols,
                        float * dst, bool bf16_round) {
    if (raw_type == GGML_MXFP8) {
        if (bf16_round) decode_mxfp8_row<false, true>(raw, cols, dst);
        else decode_mxfp8_row<false, false>(raw, cols, dst);
        return;
    }
    if (raw_type == GGML_MXFP8_BLK) {
        if (bf16_round) decode_mxfp8_row<true, true>(raw, cols, dst);
        else decode_mxfp8_row<true, false>(raw, cols, dst);
        return;
    }
    dequantize_host_rows(raw_type, raw, size_t(raw_row_bytes), dst, 1, int64_t(cols));
    if (bf16_round) round_bf16_buf(dst, cols);
}

inline void copy_f32_row(const float * src, size_t cols, float * dst, bool bf16_round) noexcept {
    if (bf16_round) {
        for (size_t j = 0; j < cols; ++j) dst[j] = round_bf16(src[j]);
    } else {
        std::memcpy(dst, src, cols * sizeof(float));
    }
}

size_t compact_cache_total_bytes(size_t cap, size_t row_bytes) noexcept {
    if (cap == 0) return 0;
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    if (row_bytes > kMax - kCompactMetaPerSlot) return kMax;
    const size_t per_slot = row_bytes + kCompactMetaPerSlot;
    size_t ht = 16;
    const size_t want_ht = cap > (kMax / 2u) ? kMax : cap * 2u;
    while (ht < want_ht && ht <= (kMax >> 1)) ht <<= 1;
    if (ht < want_ht) return kMax;
    if (cap > kMax / per_slot) return kMax;
    const size_t slot_b = cap * per_slot;
    if (ht > kMax / sizeof(int32_t)) return kMax;
    const size_t bkt_b = ht * sizeof(int32_t);
    return (slot_b > kMax - bkt_b) ? kMax : (slot_b + bkt_b);
}

size_t compact_cache_capacity(size_t budget, size_t row_bytes, size_t max_rows) noexcept {
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    if (budget == 0 || row_bytes == 0 || max_rows == 0 || row_bytes > kMax - kCompactMetaPerSlot) return 0;
    const size_t per_slot = row_bytes + kCompactMetaPerSlot;
    // Clamp budget to kMax - 1 so kMax overflow sentinel from compact_cache_total_bytes() is always rejected.
    const size_t budget_lim = std::min(budget, kMax - 1u);
    const size_t ht_max_cap = (kMax >> 2) / sizeof(int32_t);
    size_t lo = 0;
    size_t hi = std::min({budget_lim / per_slot, max_rows, ht_max_cap});
    while (lo < hi) {
        const size_t mid = lo + (hi - lo + 1u) / 2u;
        if (compact_cache_total_bytes(mid, row_bytes) <= budget_lim) lo = mid;
        else hi = mid - 1u;
    }
    return lo;
}

}  // namespace

void ds41_engram_hash_step(const Ds41Config & cfg, int32_t tok, const std::vector<int32_t> & prev,
                           std::vector<int64_t> & out) {
    const size_t n_modules = cfg.engram_layers.size();
    const int cols = cfg.engram_cols;
    out.assign(n_modules * static_cast<size_t>(cols), -1);
    if (n_modules == 0) return;

    const int ngram = cfg.engram_ngram_size;
    const int heads = cfg.engram_heads_per_ngram;
    const uint64_t pad_mapped = static_cast<uint64_t>(cfg.engram_token_map[static_cast<size_t>(cfg.engram_pad_token_id)]);
    auto map_tok = [&](int32_t t) -> int32_t {
        if (t < 0 || static_cast<size_t>(t) >= cfg.engram_token_map.size()) return -1;
        return cfg.engram_token_map[static_cast<size_t>(t)];
    };

    std::vector<uint64_t> toks(static_cast<size_t>(ngram), pad_mapped);
    bool blocked = false;
    for (int s = 0; s < ngram; ++s) {
        int32_t raw = -1;
        if (s == 0) {
            raw = tok;
        } else if (static_cast<size_t>(s) <= prev.size()) {
            raw = prev[prev.size() - static_cast<size_t>(s)];
        } else {
            blocked = true;
        }
        const int32_t mapped = blocked ? -1 : map_tok(raw);
        if (mapped < 0) blocked = true;
        toks[static_cast<size_t>(s)] = blocked ? pad_mapped : static_cast<uint64_t>(mapped);
    }

    for (size_t e = 0; e < n_modules; ++e) {
        const uint64_t * mult = cfg.engram_multipliers.data() + e * static_cast<size_t>(ngram);
        const uint64_t * offs = cfg.engram_head_offsets.data() + e * static_cast<size_t>(cols);
        const uint64_t * prms = cfg.engram_head_primes.data() + e * static_cast<size_t>(cols);
        uint64_t rolling = toks[0] * mult[0];
        for (int n = 1; n < ngram; ++n) {
            rolling ^= (toks[static_cast<size_t>(n)] * mult[static_cast<size_t>(n)]);
            for (int h = 0; h < heads; ++h) {
                const size_t col = static_cast<size_t>((n - 1) * heads + h);
                out[e * static_cast<size_t>(cols) + col] = static_cast<int64_t>((rolling % prms[col]) + offs[col]);
            }
        }
    }
}

std::vector<int64_t> ds41_engram_hash_sequence(const Ds41Config & cfg, const std::vector<int32_t> & tokens) {
    const size_t n_modules = cfg.engram_layers.size();
    const size_t cols = static_cast<size_t>(cfg.engram_cols);
    const size_t T = tokens.size();
    std::vector<int64_t> out(n_modules * T * cols, -1);
    if (n_modules == 0 || cols == 0 || T == 0) return out;

    std::vector<int32_t> prev;
    std::vector<int64_t> step_out;
    for (size_t t = 0; t < T; ++t) {
        prev.clear();
        const size_t lookback = std::min(t, static_cast<size_t>(cfg.engram_ngram_size - 1));
        for (size_t k = lookback; k > 0; --k) prev.push_back(tokens[t - k]);
        ds41_engram_hash_step(cfg, tokens[t], prev, step_out);
        for (size_t e = 0; e < n_modules; ++e) {
            const int64_t * src = step_out.data() + e * cols;
            int64_t * dst = out.data() + (e * T + t) * cols;
            std::memcpy(dst, src, cols * sizeof(int64_t));
        }
    }
    return out;
}

struct Ds41RowReader::RowCache {
    static constexpr uint8_t kMaxRef = 3;
    static constexpr uint8_t kPrefetchPin = 4;  // temporary ref during prefetch_rows(), clamped to kMaxRef on exit
    std::mutex mu;
    bool compact = false;
    size_t cols = 0;
    size_t raw_row_bytes = 0;
    size_t cap = 0;
    size_t mask = 0;
    size_t hand = 0;
    std::vector<float> data;
    std::vector<uint8_t> raw_data;
    std::vector<int64_t> slot_row;
    std::vector<int32_t> buckets;
    std::vector<int32_t> next;
    std::vector<uint8_t> ref;
    uint64_t hits = 0;
    uint64_t misses = 0;

    static size_t bucket_of(int64_t row, size_t m) {
        uint64_t x = static_cast<uint64_t>(row) + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        return static_cast<size_t>(x) & m;
    }

    RowCache(size_t c, size_t rows_cap, size_t raw_bytes = 0)
        : compact(raw_bytes > 0), cols(c), raw_row_bytes(raw_bytes), cap(rows_cap) {
        size_t ht = 16;
        while (ht < cap * 2u) ht <<= 1;
        mask = ht - 1u;
        if (compact) raw_data.resize(cap * raw_row_bytes);
        else data.resize(cap * cols);
        slot_row.assign(cap, -1);
        buckets.assign(ht, -1);
        next.assign(cap, -1);
        ref.assign(cap, 0);
    }

    size_t reported_bytes() const noexcept {
        return compact ? compact_cache_total_bytes(cap, raw_row_bytes) : (data.size() * sizeof(float));
    }

    int32_t lookup_locked(int64_t row) {
        for (int32_t s = buckets[bucket_of(row, mask)]; s >= 0; s = next[size_t(s)]) {
            if (slot_row[size_t(s)] == row) {
                if (ref[size_t(s)] < kMaxRef) ++ref[size_t(s)];
                return s;
            }
        }
        return -1;
    }

    void unlink_locked(int32_t s, int64_t old_row) {
        const size_t b = bucket_of(old_row, mask);
        int32_t * cur = &buckets[b];
        while (*cur >= 0) {
            if (*cur == s) {
                *cur = next[size_t(s)];
                next[size_t(s)] = -1;
                return;
            }
            cur = &next[size_t(*cur)];
        }
    }

    int32_t alloc_slot_locked(int64_t row, uint8_t init_ref) {
        for (;;) {
            const size_t s = hand;
            hand = (hand + 1u == cap) ? 0u : (hand + 1u);
            if (slot_row[s] >= 0) {
                if (ref[s] > 0) {
                    --ref[s];
                    continue;
                }
                unlink_locked(int32_t(s), slot_row[s]);
            }
            slot_row[s] = row;
            ref[s] = init_ref;
            const size_t b = bucket_of(row, mask);
            next[s] = buckets[b];
            buckets[b] = int32_t(s);
            return int32_t(s);
        }
    }

    int32_t insert_f32_locked(int64_t row, const float * src, uint8_t init_ref = 1) {
        if (const int32_t existing = lookup_locked(row); existing >= 0) {
            if (ref[size_t(existing)] < init_ref) ref[size_t(existing)] = init_ref;
            return existing;
        }
        const int32_t s = alloc_slot_locked(row, init_ref);
        std::memcpy(data.data() + size_t(s) * cols, src, cols * sizeof(float));
        return s;
    }

    int32_t insert_raw_locked(int64_t row, const uint8_t * src, uint8_t init_ref = 1) {
        if (const int32_t existing = lookup_locked(row); existing >= 0) {
            if (ref[size_t(existing)] < init_ref) ref[size_t(existing)] = init_ref;
            return existing;
        }
        const int32_t s = alloc_slot_locked(row, init_ref);
        std::memcpy(raw_data.data() + size_t(s) * raw_row_bytes, src, raw_row_bytes);
        return s;
    }
};

struct Ds41RowReader::WorkerPool {
    static constexpr uint64_t kDefaultGiantTableBytes = uint64_t(1) << 30;
    static constexpr uint64_t kDefaultDropPeriodBytes = uint64_t(64) << 20;
    std::mutex mu;
    std::unique_ptr<CpuPool> cpu;
    unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    std::atomic<uint64_t> drop_period{0};
    std::atomic<uint64_t> uncached_bytes{0};
    std::atomic<uint64_t> drops{0};

    void ensure_cpu_pool_locked(size_t nth) {
        const int want_pool = int(std::min<size_t>(32, std::max<size_t>(nth, std::min<size_t>(16, hw))));
        if (!cpu || cpu->threads() < int(nth)) {
            cpu = std::make_unique<CpuPool>(std::max(want_pool, int(nth)));
        }
    }

    template <class Fn>
    void run_best_effort(size_t n_items, size_t min_per_thread, size_t max_threads, Fn && fn) {
        const size_t nth = std::min({max_threads, size_t(hw), n_items / std::max<size_t>(1, min_per_thread)});
        if (nth <= 1) {
            fn(0, n_items);
            return;
        }
        std::unique_lock<std::mutex> try_lk(mu, std::try_to_lock);
        if (!try_lk.owns_lock()) {
            fn(0, n_items);
            return;
        }
        try {
            ensure_cpu_pool_locked(nth);
        } catch (const std::system_error &) {
            try_lk.unlock();
            fn(0, n_items);
            return;
        }
        cpu->run(int(nth), [&](int tid) {
            const size_t lo = (n_items * size_t(tid)) / nth;
            const size_t hi = (n_items * size_t(tid + 1)) / nth;
            if (lo < hi) fn(lo, hi);
        });
    }

    template <class Fn>
    void run_io(size_t n_items, size_t nthreads, Fn && fn) {
        if (nthreads <= 1) {
            fn(0, n_items);
            return;
        }
        {
            std::unique_lock<std::mutex> try_lk(mu, std::try_to_lock);
            if (try_lk.owns_lock()) {
                ensure_cpu_pool_locked(nthreads);
                cpu->run(int(nthreads), [&](int tid) {
                    const size_t lo = (n_items * size_t(tid)) / nthreads;
                    const size_t hi = (n_items * size_t(tid + 1)) / nthreads;
                    if (lo < hi) fn(lo, hi);
                });
                return;
            }
        }
        std::exception_ptr err;
        std::mutex err_mu;
        auto run_slice = [&](size_t lo, size_t hi) {
            try {
                if (lo < hi) fn(lo, hi);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err) err = std::current_exception();
            }
        };
        struct AutoJoin {
            std::vector<std::thread> threads;
            ~AutoJoin() {
                for (auto & th : threads) if (th.joinable()) th.join();
            }
        } pool;
        pool.threads.reserve(nthreads - 1);
        for (size_t tid = 1; tid < nthreads; ++tid) {
            const size_t lo = (n_items * tid) / nthreads;
            const size_t hi = (n_items * (tid + 1)) / nthreads;
            pool.threads.emplace_back(run_slice, lo, hi);
        }
        run_slice(0, n_items / nthreads);
        for (auto & th : pool.threads) th.join();
        if (err) std::rethrow_exception(err);
    }
};

Ds41RowReader::Ds41RowReader() = default;
Ds41RowReader::~Ds41RowReader() = default;
Ds41RowReader::Ds41RowReader(Ds41RowReader &&) noexcept = default;
Ds41RowReader & Ds41RowReader::operator=(Ds41RowReader &&) noexcept = default;

void Ds41RowReader::open(const GgufFile & g, const std::string & tensor_name) {
    file_.reset();
    gather_ = nullptr;
    gather_raw_ = nullptr;
    raw_type_ = 0;
    raw_row_bytes_ = 0;
    cache_.reset();
    pool_ = std::make_unique<WorkerPool>();
    const auto it = g.tensors.find(tensor_name);
    if (it == g.tensors.end())
        throw std::runtime_error("ds41: missing tensor " + tensor_name);
    const GgufTensor & t = it->second;
    if (t.ne.size() != 2 || t.ne[0] == 0)
        throw std::runtime_error("ds41: tensor " + tensor_name + " must be 2-D for row reads");
    if (t.ne[0] > uint64_t(std::numeric_limits<int>::max()) ||
        t.ne[0] > std::numeric_limits<uint64_t>::max() / sizeof(float) ||
        t.ne[1] > uint64_t(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error("ds41: tensor " + tensor_name + " dimensions overflow row reader bounds");
    }
    type_ = t.type;
    cols_ = int(t.ne[0]);
    num_rows_ = static_cast<int64_t>(t.ne[1]);
    const uint64_t f32_row_b = t.ne[0] * sizeof(float);
    if (t.gather) {
        gather_ = t.gather;
        base_offset_ = 0;
        row_bytes_ = 0;
        if (t.gather_raw && t.gather_raw_type != 0) {
            uint64_t blk = 0, bpb = 0;
            if (gguf_block_layout(t.gather_raw_type, blk, bpb) && t.ne[0] % blk == 0) {
                const uint64_t rb = (t.ne[0] / blk) * bpb;
                if (rb > 0 && rb < f32_row_b) {
                    gather_raw_ = t.gather_raw;
                    raw_type_ = t.gather_raw_type;
                    raw_row_bytes_ = rb;
                }
            }
        }
        return;
    }
    if (t.built())
        throw std::runtime_error("ds41: virtual tensor " + tensor_name + " must provide a row-gather callback");
    uint64_t blk = 0, bpb = 0;
    if (!gguf_block_layout(t.type, blk, bpb) || t.ne[0] % blk != 0)
        throw std::runtime_error("ds41: unsupported dtype " + std::to_string(t.type) + " for " + tensor_name);

    row_bytes_ = (t.ne[0] / blk) * bpb;
    if (row_bytes_ > 0 && row_bytes_ < f32_row_b) {
        raw_type_ = t.type;
        raw_row_bytes_ = row_bytes_;
    }
    const std::string & fpath = t.file.empty() ? g.path : t.file;
    auto opened = std::make_unique<os::ReadFile>(fpath);
    if (!opened->ok())
        throw std::runtime_error("ds41: cannot open " + fpath + " for " + tensor_name);
    // Scattered random row gathers (e.g. 110 GB per_layer_token_embd.weight) must disable 128 KB OS sequential readahead.
    opened->advise_random();
    file_ = std::move(opened);
    base_offset_ = t.offset;
    const uint64_t table_bytes = uint64_t(num_rows_) * row_bytes_;
    if (table_bytes >= WorkerPool::kDefaultGiantTableBytes) {
        pool_->drop_period.store(WorkerPool::kDefaultDropPeriodBytes, std::memory_order_relaxed);
    }
}

void Ds41RowReader::set_cache_bytes(size_t bytes) {
    cache_.reset();
    if (!is_open() || !bytes || cols_ <= 0 || num_rows_ <= 0) return;
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    const size_t ht_max_cap = (kMax >> 2) / sizeof(int32_t);
    const size_t max_rows = std::min({size_t(num_rows_), size_t(std::numeric_limits<int32_t>::max()), ht_max_cap});
    if (raw_row_bytes_ > 0) {
        const size_t rows_cap = compact_cache_capacity(bytes, size_t(raw_row_bytes_), max_rows);
        if (rows_cap < 16) return;
        cache_ = std::make_unique<RowCache>(size_t(cols_), rows_cap, size_t(raw_row_bytes_));
        return;
    }
    const size_t row_f32_bytes = size_t(cols_) * sizeof(float);
    const size_t f32_max = std::min(max_rows, kMax / row_f32_bytes);
    const size_t rows_cap = std::min(bytes / row_f32_bytes, f32_max);
    if (rows_cap < 16) return;
    cache_ = std::make_unique<RowCache>(size_t(cols_), rows_cap);
}

void Ds41RowReader::set_drop_period_bytes(uint64_t bytes) {
    if (!pool_) pool_ = std::make_unique<WorkerPool>();
    pool_->drop_period.store(bytes, std::memory_order_relaxed);
    pool_->uncached_bytes.store(0, std::memory_order_relaxed);
}

size_t Ds41RowReader::cache_bytes() const {
    return cache_ ? cache_->reported_bytes() : 0;
}

size_t Ds41RowReader::cache_capacity_rows() const {
    return cache_ ? cache_->cap : 0;
}

uint64_t Ds41RowReader::cache_hits() const {
    if (!cache_) return 0;
    std::lock_guard<std::mutex> lk(cache_->mu);
    return cache_->hits;
}

uint64_t Ds41RowReader::cache_misses() const {
    if (!cache_) return 0;
    std::lock_guard<std::mutex> lk(cache_->mu);
    return cache_->misses;
}

uint64_t Ds41RowReader::cache_drops() const {
    return pool_ ? pool_->drops.load(std::memory_order_relaxed) : 0;
}

void Ds41RowReader::note_uncached_bytes(uint64_t bytes) const noexcept {
    if (!bytes || !file_ || !pool_) return;
    const uint64_t period = pool_->drop_period.load(std::memory_order_relaxed);
    if (!period) return;
    // Periodically evict raw compressed file pages from OS page cache on giant (>= 1 GiB) tables
    // (hot rows live in RowCache; keeping 20+ GiB of stale 4 KB file pages starves unified GPU RAM).
    const uint64_t prev = pool_->uncached_bytes.fetch_add(bytes, std::memory_order_relaxed);
    const uint64_t total = prev + bytes;
    if (total >= period) {
        uint64_t expected = total;
        if (pool_->uncached_bytes.compare_exchange_strong(expected, 0, std::memory_order_relaxed)) {
            if (file_->drop_cache(base_offset_, uint64_t(num_rows_) * row_bytes_)) {
                pool_->drops.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
}

void Ds41RowReader::fetch_sorted_raw(const std::vector<uint64_t> & uniq_rows, uint8_t * dst_raw) const {
    const size_t n = uniq_rows.size();
    if (n == 0) return;
    if (gather_raw_) {
        gather_raw_(uniq_rows, dst_raw);
        return;
    }
    const size_t rb = size_t(raw_row_bytes_);
    auto process_range = [&](size_t lo, size_t hi) {
        for (size_t k = lo; k < hi; ++k) {
            const uint64_t off = base_offset_ + uniq_rows[k] * raw_row_bytes_;
            read_exact(*file_, dst_raw + k * rb, rb, off);
        }
    };
    const unsigned hw = pool_ ? pool_->hw : std::max(1u, std::thread::hardware_concurrency());
    const size_t nthreads = ds41_engram_gather_threads(n, hw);
    if (pool_) pool_->run_io(n, nthreads, process_range);
    else process_range(0, n);
    note_uncached_bytes(uint64_t(n) * std::max<uint64_t>(4096, raw_row_bytes_));
}

void Ds41RowReader::prefetch_rows(const int64_t * rows, size_t count,
                                  const std::atomic<bool> * cancel,
                                  const std::function<void()> & before_chunk) const {
    if (!is_open() || count == 0 || !cache_) return;
    if (cancel && cancel->load(std::memory_order_acquire)) return;

    std::vector<int64_t> valid;
    valid.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const int64_t r = rows[i];
        if (r < 0) continue;
        if (r >= num_rows_) {
            throw std::runtime_error("ds41: row index " + std::to_string(r) + " out of bounds (" +
                                     std::to_string(num_rows_) + ")");
        }
        valid.push_back(r);
    }
    if (valid.empty()) return;
    if (cancel && cancel->load(std::memory_order_acquire)) return;

    std::sort(valid.begin(), valid.end());
    if (cancel && cancel->load(std::memory_order_acquire)) return;
    std::vector<std::pair<int64_t, uint32_t>> uniq_freq;
    uniq_freq.reserve(valid.size());
    for (size_t i = 0; i < valid.size();) {
        size_t j = i + 1;
        while (j < valid.size() && valid[j] == valid[i]) ++j;
        uniq_freq.emplace_back(valid[i], uint32_t(std::min<size_t>(j - i, std::numeric_limits<uint32_t>::max())));
        i = j;
    }

    std::vector<std::pair<int64_t, uint32_t>> missing;
    missing.reserve(uniq_freq.size());
    std::vector<int32_t> pinned_slots;
    pinned_slots.reserve(std::min(uniq_freq.size(), cache_->cap));
    struct UnpinGuard {
        RowCache * c;
        std::vector<int32_t> * slots;
        ~UnpinGuard() noexcept {
            if (!c || !slots || slots->empty()) return;
            std::lock_guard<std::mutex> lk(c->mu);
            for (int32_t s : *slots) {
                if (s >= 0 && size_t(s) < c->cap && c->ref[size_t(s)] > RowCache::kMaxRef) {
                    c->ref[size_t(s)] = RowCache::kMaxRef;
                }
            }
        }
    } unpin_guard{cache_.get(), &pinned_slots};

    size_t cap_lim = 0;
    {
        std::lock_guard<std::mutex> lk(cache_->mu);
        size_t batch_hits = 0;
        for (const auto & rf : uniq_freq) {
            const int32_t s = cache_->lookup_locked(rf.first);
            if (s >= 0) {
                // Temporarily pin this batch's already-cached rows above kMaxRef so CLOCK never evicts them
                // during prefetch insertion; UnpinGuard restores ref <= kMaxRef on normal, cancel, or throw exit.
                cache_->ref[size_t(s)] = RowCache::kPrefetchPin;
                pinned_slots.push_back(s);
                ++batch_hits;
            } else {
                missing.push_back(rf);
            }
        }
        const size_t avail = (cache_->cap > batch_hits) ? (cache_->cap - batch_hits) : 0u;
        cap_lim = std::min(std::max<size_t>(1, (cache_->cap * 3u) / 4u), avail);
    }
    if (missing.empty() || cap_lim == 0) return;

    // Never insert more than min(75% of cache, remaining non-hit slots) so newly fetched rows cannot evict
    // either each other or already-cached hits from this same prompt.
    if (missing.size() > cap_lim) {
        auto by_freq = [](const auto & a, const auto & b) {
            return a.second != b.second ? (a.second > b.second) : (a.first < b.first);
        };
        std::nth_element(missing.begin(), missing.begin() + std::ptrdiff_t(cap_lim), missing.end(), by_freq);
        missing.resize(cap_lim);
        std::sort(missing.begin(), missing.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
    }

    if (cancel && cancel->load(std::memory_order_acquire)) return;

    constexpr size_t kPauseChunkRows = 4096u;
    const size_t cols = size_t(cols_);
    if (cache_->compact) {
        const size_t rb = size_t(raw_row_bytes_);
        size_t chunk_cap = bounded_row_chunk(missing.size(), rb);
        if (before_chunk) chunk_cap = std::min(chunk_cap, kPauseChunkRows);
        std::vector<uint64_t> chunk_u64;
        chunk_u64.reserve(chunk_cap);
        std::vector<uint8_t> raw_buf(chunk_cap * rb);
        for (size_t base = 0; base < missing.size(); base += chunk_cap) {
            if (cancel && cancel->load(std::memory_order_acquire)) return;
            if (before_chunk) before_chunk();
            if (cancel && cancel->load(std::memory_order_acquire)) return;
            const size_t n = std::min(chunk_cap, missing.size() - base);
            chunk_u64.resize(n);
            for (size_t i = 0; i < n; ++i) chunk_u64[i] = uint64_t(missing[base + i].first);
            fetch_sorted_raw(chunk_u64, raw_buf.data());
            if (cancel && cancel->load(std::memory_order_acquire)) return;
            std::lock_guard<std::mutex> lk(cache_->mu);
            for (size_t i = 0; i < n; ++i) {
                pinned_slots.push_back(
                    cache_->insert_raw_locked(missing[base + i].first, raw_buf.data() + i * rb, RowCache::kPrefetchPin));
            }
        }
    } else {
        size_t chunk_cap = bounded_row_chunk(missing.size(), cols * sizeof(float));
        if (before_chunk) chunk_cap = std::min(chunk_cap, kPauseChunkRows);
        std::vector<int64_t> chunk_i64;
        chunk_i64.reserve(chunk_cap);
        std::vector<float> f32_buf(chunk_cap * cols);
        for (size_t base = 0; base < missing.size(); base += chunk_cap) {
            if (cancel && cancel->load(std::memory_order_acquire)) return;
            if (before_chunk) before_chunk();
            if (cancel && cancel->load(std::memory_order_acquire)) return;
            const size_t n = std::min(chunk_cap, missing.size() - base);
            chunk_i64.resize(n);
            for (size_t i = 0; i < n; ++i) chunk_i64[i] = missing[base + i].first;
            gather_uncached_f32(chunk_i64.data(), n, f32_buf.data(), /*bf16_round=*/false);
            if (cancel && cancel->load(std::memory_order_acquire)) return;
            std::lock_guard<std::mutex> lk(cache_->mu);
            for (size_t i = 0; i < n; ++i) {
                pinned_slots.push_back(
                    cache_->insert_f32_locked(chunk_i64[i], f32_buf.data() + i * cols, RowCache::kPrefetchPin));
            }
        }
    }
}

void Ds41RowReader::gather_f32(const int64_t * rows, size_t count, float * dst, bool bf16_round) const {
    if (count == 0) return;
    if (!is_open()) throw std::runtime_error("ds41: row reader not opened");
    if (!cache_) {
        gather_uncached_f32(rows, count, dst, bf16_round);
        return;
    }

    // Pre-validate all row indices before acquiring cache_->mu so out-of-bounds inputs leave cache state untouched.
    for (size_t i = 0; i < count; ++i) {
        if (rows[i] >= num_rows_) {
            throw std::runtime_error("ds41: row index " + std::to_string(rows[i]) + " out of bounds (" +
                                     std::to_string(num_rows_) + ")");
        }
    }

    const size_t cols = static_cast<size_t>(cols_);
    const bool compact = cache_->compact;
    const size_t rb = cache_->raw_row_bytes;
    std::vector<std::pair<int64_t, size_t>> misses;
    misses.reserve(std::min<size_t>(count, 256));

    if (count < kParallelDecodeMinRows) {
        std::lock_guard<std::mutex> lk(cache_->mu);
        for (size_t i = 0; i < count; ++i) {
            const int64_t r = rows[i];
            if (r < 0) {
                std::fill(dst + i * cols, dst + (i + 1) * cols, 0.0f);
                continue;
            }
            const int32_t s = cache_->lookup_locked(r);
            if (s >= 0) {
                if (compact) {
                    decode_compact_row(raw_type_, raw_row_bytes_, cache_->raw_data.data() + size_t(s) * rb, cols,
                                       dst + i * cols, bf16_round);
                } else {
                    copy_f32_row(cache_->data.data() + size_t(s) * cols, cols, dst + i * cols, bf16_round);
                }
                ++cache_->hits;
            } else {
                ++cache_->misses;
                misses.emplace_back(r, i);
            }
        }
    } else {
        std::vector<int32_t> hit_slots(count, -1);
        size_t hit_or_zero = 0;
        std::lock_guard<std::mutex> lk(cache_->mu);
        for (size_t i = 0; i < count; ++i) {
            const int64_t r = rows[i];
            if (r < 0) {
                hit_slots[i] = -2;
                ++hit_or_zero;
                continue;
            }
            const int32_t s = cache_->lookup_locked(r);
            if (s >= 0) {
                hit_slots[i] = s;
                ++hit_or_zero;
                ++cache_->hits;
            } else {
                ++cache_->misses;
                misses.emplace_back(r, i);
            }
        }
        if (hit_or_zero > 0) {
            // Decode/copy cached hits in parallel while holding cache_->mu so slots cannot be evicted mid-read.
            auto emit_hits = [&](size_t lo, size_t hi) {
                for (size_t i = lo; i < hi; ++i) {
                    const int32_t s = hit_slots[i];
                    if (s == -1) continue;
                    if (s == -2) {
                        std::fill(dst + i * cols, dst + (i + 1) * cols, 0.0f);
                    } else if (compact) {
                        decode_compact_row(raw_type_, raw_row_bytes_, cache_->raw_data.data() + size_t(s) * rb, cols,
                                           dst + i * cols, bf16_round);
                    } else {
                        copy_f32_row(cache_->data.data() + size_t(s) * cols, cols, dst + i * cols, bf16_round);
                    }
                }
            };
            if (pool_ && hit_or_zero >= kParallelDecodeMinRows) {
                pool_->run_best_effort(count, 256u, 8u, emit_hits);
            } else {
                emit_hits(0, count);
            }
        }
    }

    if (!misses.empty()) {
        std::sort(misses.begin(), misses.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        std::vector<std::pair<size_t, size_t>> groups;
        groups.reserve(misses.size());
        for (size_t i = 0; i < misses.size();) {
            size_t j = i + 1;
            while (j < misses.size() && misses[j].first == misses[i].first) ++j;
            groups.emplace_back(i, j);
            i = j;
        }
        if (compact) {
            const size_t chunk_cap = bounded_row_chunk(groups.size(), rb);
            std::vector<uint64_t> uniq_chunk;
            uniq_chunk.reserve(chunk_cap);
            std::vector<uint8_t> fetched_raw(chunk_cap * rb);
            for (size_t g0 = 0; g0 < groups.size(); g0 += chunk_cap) {
                const size_t n = std::min(chunk_cap, groups.size() - g0);
                uniq_chunk.resize(n);
                for (size_t u = 0; u < n; ++u) uniq_chunk[u] = uint64_t(misses[groups[g0 + u].first].first);
                fetch_sorted_raw(uniq_chunk, fetched_raw.data());
                auto scatter = [&](size_t lo, size_t hi) {
                    for (size_t u = lo; u < hi; ++u) {
                        const auto [i0, i1] = groups[g0 + u];
                        float * first = dst + misses[i0].second * cols;
                        decode_compact_row(raw_type_, raw_row_bytes_, fetched_raw.data() + u * rb, cols, first,
                                           bf16_round);
                        for (size_t k = i0 + 1; k < i1; ++k) {
                            std::memcpy(dst + misses[k].second * cols, first, cols * sizeof(float));
                        }
                    }
                };
                if (pool_) pool_->run_best_effort(n, 256u, 8u, scatter);
                else scatter(0, n);
                std::lock_guard<std::mutex> lk(cache_->mu);
                for (size_t u = 0; u < n; ++u) {
                    cache_->insert_raw_locked(misses[groups[g0 + u].first].first, fetched_raw.data() + u * rb);
                }
            }
        } else {
            const size_t chunk_cap = bounded_row_chunk(groups.size(), cols * sizeof(float));
            std::vector<int64_t> uniq_chunk;
            uniq_chunk.reserve(chunk_cap);
            std::vector<float> fetched(chunk_cap * cols);
            for (size_t g0 = 0; g0 < groups.size(); g0 += chunk_cap) {
                const size_t n = std::min(chunk_cap, groups.size() - g0);
                uniq_chunk.resize(n);
                for (size_t u = 0; u < n; ++u) uniq_chunk[u] = misses[groups[g0 + u].first].first;
                gather_uncached_f32(uniq_chunk.data(), n, fetched.data(), /*bf16_round=*/false);
                auto scatter = [&](size_t lo, size_t hi) {
                    for (size_t u = lo; u < hi; ++u) {
                        const auto [i0, i1] = groups[g0 + u];
                        float * first = dst + misses[i0].second * cols;
                        copy_f32_row(fetched.data() + u * cols, cols, first, bf16_round);
                        for (size_t k = i0 + 1; k < i1; ++k) {
                            std::memcpy(dst + misses[k].second * cols, first, cols * sizeof(float));
                        }
                    }
                };
                if (pool_) pool_->run_best_effort(n, 256u, 8u, scatter);
                else scatter(0, n);
                std::lock_guard<std::mutex> lk(cache_->mu);
                for (size_t u = 0; u < n; ++u) {
                    cache_->insert_f32_locked(uniq_chunk[u], fetched.data() + u * cols);
                }
            }
        }
    }
}

void Ds41RowReader::gather_uncached_f32(const int64_t * rows, size_t count, float * dst, bool bf16_round) const {
    if (count == 0) return;
    if (!is_open()) throw std::runtime_error("ds41: row reader not opened");

    if (gather_) {
        std::vector<uint64_t> valid_rows;
        std::vector<size_t> valid_pos;
        valid_rows.reserve(count);
        valid_pos.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const int64_t r = rows[i];
            if (r < 0) {
                std::fill(dst + i * static_cast<size_t>(cols_), dst + (i + 1) * static_cast<size_t>(cols_), 0.0f);
                continue;
            }
            if (r >= num_rows_)
                throw std::runtime_error("ds41: row index " + std::to_string(r) + " out of bounds (" +
                                         std::to_string(num_rows_) + ")");
            valid_rows.push_back(static_cast<uint64_t>(r));
            valid_pos.push_back(i);
        }
        if (!valid_rows.empty()) {
            const size_t cols = static_cast<size_t>(cols_);
            if (valid_rows.size() == count) {
                gather_(valid_rows, dst);
                if (bf16_round) round_bf16_buf(dst, count * cols);
            } else {
                std::vector<float> tmp(valid_rows.size() * cols);
                gather_(valid_rows, tmp.data());
                if (bf16_round) round_bf16_buf(tmp.data(), tmp.size());
                for (size_t k = 0; k < valid_pos.size(); ++k)
                    std::memcpy(dst + valid_pos[k] * cols, tmp.data() + k * cols, cols * sizeof(float));
            }
        }
        return;
    }

    for (size_t i = 0; i < count; ++i) {
        if (rows[i] >= num_rows_)
            throw std::runtime_error("ds41: row index " + std::to_string(rows[i]) + " out of bounds (" +
                                     std::to_string(num_rows_) + ")");
    }

    // Zero-allocation fast path for single-row decode / DSpark anchor gathers.
    if (count == 1) {
        const int64_t r = rows[0];
        if (r < 0) {
            std::fill(dst, dst + cols_, 0.0f);
            return;
        }
        alignas(16) uint8_t stack_buf[16384];
        std::vector<uint8_t> heap_buf;
        uint8_t * raw_ptr = stack_buf;
        if (row_bytes_ > sizeof(stack_buf)) {
            heap_buf.resize(static_cast<size_t>(row_bytes_));
            raw_ptr = heap_buf.data();
        }
        const uint64_t off = base_offset_ + static_cast<uint64_t>(r) * row_bytes_;
        read_exact(*file_, raw_ptr, static_cast<size_t>(row_bytes_), off);
        note_uncached_bytes(std::max<uint64_t>(4096, row_bytes_));
        dequantize_host_rows(type_, raw_ptr, static_cast<size_t>(row_bytes_), dst, 1, cols_);
        if (bf16_round) round_bf16_buf(dst, static_cast<size_t>(cols_));
        return;
    }

    std::vector<size_t> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rows[a] < rows[b]; });

    std::atomic<uint64_t> batch_read_rows{0};
    auto process_range = [&](size_t lo, size_t hi) {
        std::vector<uint8_t> raw(static_cast<size_t>(row_bytes_));
        int64_t prev_r = -2;
        const float * prev_out = nullptr;
        uint64_t local_reads = 0;
        for (size_t k = lo; k < hi; ++k) {
            const size_t idx = order[k];
            const int64_t r = rows[idx];
            float * out = dst + idx * static_cast<size_t>(cols_);
            if (r < 0) {
                std::fill(out, out + cols_, 0.0f);
                continue;
            }
            if (r == prev_r && prev_out) {
                std::memcpy(out, prev_out, static_cast<size_t>(cols_) * sizeof(float));
                continue;
            }
            const uint64_t off = base_offset_ + static_cast<uint64_t>(r) * row_bytes_;
            read_exact(*file_, raw.data(), static_cast<size_t>(row_bytes_), off);
            ++local_reads;
            dequantize_host_rows(type_, raw.data(), static_cast<size_t>(row_bytes_), out, 1, cols_);
            if (bf16_round) round_bf16_buf(out, static_cast<size_t>(cols_));
            prev_r = r;
            prev_out = out;
        }
        if (local_reads) batch_read_rows.fetch_add(local_reads, std::memory_order_relaxed);
    };

    const unsigned hw = pool_ ? pool_->hw : std::max(1u, std::thread::hardware_concurrency());
    const size_t nthreads = ds41_engram_gather_threads(count, hw);
    if (pool_) pool_->run_io(count, nthreads, process_range);
    else process_range(0, count);
    note_uncached_bytes(batch_read_rows.load(std::memory_order_relaxed) * std::max<uint64_t>(4096, row_bytes_));
}

}  // namespace tqllm
