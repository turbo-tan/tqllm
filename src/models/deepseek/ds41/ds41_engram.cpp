#include "ds41_engram.hpp"
#include "cpu_pool.hpp"
#include "dequant.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace tqllm {
namespace {

void read_exact(const os::ReadFile & file, void * dst, size_t n, uint64_t off) {
    if (file.read_at(dst, n, off) != int64_t(n))
        throw std::runtime_error("ds41: positioned read failed or hit EOF");
}

float round_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return x;  // preserve NaN
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float y;
    std::memcpy(&y, &u, sizeof(y));
    return y;
}

void round_bf16_buf(float * dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = round_bf16(dst[i]);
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
    std::mutex mu;
    size_t cols = 0;
    size_t cap = 0;
    size_t mask = 0;
    size_t hand = 0;
    std::vector<float> data;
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

    RowCache(size_t c, size_t rows_cap) : cols(c), cap(rows_cap) {
        size_t ht = 16;
        while (ht < cap * 2u) ht <<= 1;
        mask = ht - 1u;
        data.resize(cap * cols);
        slot_row.assign(cap, -1);
        buckets.assign(ht, -1);
        next.assign(cap, -1);
        ref.assign(cap, 0);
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

    void insert_locked(int64_t row, const float * src) {
        if (lookup_locked(row) >= 0) return;
        for (;;) {
            const size_t s = hand;
            hand = (hand + 1u == cap) ? 0u : (hand + 1u);
            if (slot_row[s] < 0) {
                slot_row[s] = row;
                ref[s] = 1;
                const size_t b = bucket_of(row, mask);
                next[s] = buckets[b];
                buckets[b] = int32_t(s);
                std::memcpy(data.data() + s * cols, src, cols * sizeof(float));
                return;
            }
            if (ref[s] > 0) {
                --ref[s];
                continue;
            }
            unlink_locked(int32_t(s), slot_row[s]);
            slot_row[s] = row;
            ref[s] = 1;
            const size_t b = bucket_of(row, mask);
            next[s] = buckets[b];
            buckets[b] = int32_t(s);
            std::memcpy(data.data() + s * cols, src, cols * sizeof(float));
            return;
        }
    }
};

struct Ds41RowReader::WorkerPool {
    static constexpr uint64_t kDefaultGiantTableBytes = uint64_t(1) << 30;
    static constexpr uint64_t kDefaultDropPeriodBytes = uint64_t(64) << 20;
    std::mutex mu;
    std::unique_ptr<CpuPool> cpu;
    unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    uint64_t drop_period = 0;
    std::atomic<uint64_t> uncached_bytes{0};
    std::atomic<uint64_t> drops{0};
};

Ds41RowReader::Ds41RowReader() = default;
Ds41RowReader::~Ds41RowReader() = default;
Ds41RowReader::Ds41RowReader(Ds41RowReader &&) noexcept = default;
Ds41RowReader & Ds41RowReader::operator=(Ds41RowReader &&) noexcept = default;

void Ds41RowReader::open(const GgufFile & g, const std::string & tensor_name) {
    file_.reset();
    gather_ = nullptr;
    cache_.reset();
    pool_ = std::make_unique<WorkerPool>();
    const auto it = g.tensors.find(tensor_name);
    if (it == g.tensors.end())
        throw std::runtime_error("ds41: missing tensor " + tensor_name);
    const GgufTensor & t = it->second;
    if (t.ne.size() != 2 || t.ne[0] == 0)
        throw std::runtime_error("ds41: tensor " + tensor_name + " must be 2-D for row reads");
    type_ = t.type;
    cols_ = int(t.ne[0]);
    num_rows_ = static_cast<int64_t>(t.ne[1]);
    if (t.gather) {
        gather_ = t.gather;
        base_offset_ = 0;
        row_bytes_ = 0;
        return;
    }
    if (t.built())
        throw std::runtime_error("ds41: virtual tensor " + tensor_name + " must provide a row-gather callback");
    uint64_t blk = 0, bpb = 0;
    if (!gguf_block_layout(t.type, blk, bpb) || t.ne[0] % blk != 0)
        throw std::runtime_error("ds41: unsupported dtype " + std::to_string(t.type) + " for " + tensor_name);

    row_bytes_ = (t.ne[0] / blk) * bpb;
    const std::string & fpath = t.file.empty() ? g.path : t.file;
    file_ = std::make_unique<os::ReadFile>(fpath);
    if (!file_->ok())
        throw std::runtime_error("ds41: cannot open " + fpath + " for " + tensor_name);
    // Scattered random row gathers (e.g. 110 GB per_layer_token_embd.weight) must disable 128 KB OS sequential readahead.
    file_->advise_random();
    base_offset_ = t.offset;
    const uint64_t table_bytes = uint64_t(num_rows_) * row_bytes_;
    if (table_bytes >= WorkerPool::kDefaultGiantTableBytes) {
        pool_->drop_period = WorkerPool::kDefaultDropPeriodBytes;
    }
}

void Ds41RowReader::set_cache_bytes(size_t bytes) {
    cache_.reset();
    if (!bytes || cols_ <= 0 || num_rows_ <= 0) return;
    const size_t row_f32_bytes = size_t(cols_) * sizeof(float);
    const size_t rows_cap = std::min({bytes / row_f32_bytes, size_t(num_rows_),
                                      size_t(std::numeric_limits<int32_t>::max())});
    if (rows_cap < 16) return;
    cache_ = std::make_unique<RowCache>(size_t(cols_), rows_cap);
}

void Ds41RowReader::set_drop_period_bytes(uint64_t bytes) {
    if (!pool_) pool_ = std::make_unique<WorkerPool>();
    pool_->drop_period = bytes;
    pool_->uncached_bytes.store(0, std::memory_order_relaxed);
}

size_t Ds41RowReader::cache_bytes() const {
    return cache_ ? cache_->data.size() * sizeof(float) : 0;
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
    if (!bytes || !file_ || !pool_ || !pool_->drop_period) return;
    // Periodically evict raw compressed file pages from OS page cache on giant (>= 1 GiB) tables
    // (hot decoded FP32 rows live in RowCache; keeping 20+ GiB of stale 4 KB file pages starves unified GPU RAM).
    const uint64_t prev = pool_->uncached_bytes.fetch_add(bytes, std::memory_order_relaxed);
    const uint64_t total = prev + bytes;
    const uint64_t period = pool_->drop_period;
    if (total >= period) {
        uint64_t expected = total;
        if (pool_->uncached_bytes.compare_exchange_strong(expected, 0, std::memory_order_relaxed)) {
            if (file_->drop_cache(base_offset_, uint64_t(num_rows_) * row_bytes_)) {
                pool_->drops.fetch_add(1, std::memory_order_relaxed);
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

    const size_t cols = static_cast<size_t>(cols_);
    std::vector<std::pair<int64_t, size_t>> misses;
    misses.reserve(std::min<size_t>(count, 256));
    {
        std::lock_guard<std::mutex> lk(cache_->mu);
        for (size_t i = 0; i < count; ++i) {
            const int64_t r = rows[i];
            if (r < 0) {
                std::fill(dst + i * cols, dst + (i + 1) * cols, 0.0f);
                continue;
            }
            if (r >= num_rows_) {
                throw std::runtime_error("ds41: row index " + std::to_string(r) + " out of bounds (" +
                                         std::to_string(num_rows_) + ")");
            }
            const int32_t s = cache_->lookup_locked(r);
            if (s >= 0) {
                std::memcpy(dst + i * cols, cache_->data.data() + size_t(s) * cols, cols * sizeof(float));
                ++cache_->hits;
            } else {
                ++cache_->misses;
                misses.emplace_back(r, i);
            }
        }
    }

    if (!misses.empty()) {
        std::sort(misses.begin(), misses.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        std::vector<int64_t> uniq_rows;
        std::vector<std::pair<size_t, size_t>> groups;
        uniq_rows.reserve(misses.size());
        groups.reserve(misses.size());
        for (size_t i = 0; i < misses.size();) {
            size_t j = i + 1;
            while (j < misses.size() && misses[j].first == misses[i].first) ++j;
            uniq_rows.push_back(misses[i].first);
            groups.emplace_back(i, j);
            i = j;
        }
        std::vector<float> fetched(uniq_rows.size() * cols);
        gather_uncached_f32(uniq_rows.data(), uniq_rows.size(), fetched.data(), /*bf16_round=*/false);
        for (size_t g = 0; g < groups.size(); ++g) {
            const float * src = fetched.data() + g * cols;
            for (size_t k = groups[g].first; k < groups[g].second; ++k) {
                std::memcpy(dst + misses[k].second * cols, src, cols * sizeof(float));
            }
        }
        std::lock_guard<std::mutex> lk(cache_->mu);
        for (size_t g = 0; g < uniq_rows.size(); ++g) {
            cache_->insert_locked(uniq_rows[g], fetched.data() + g * cols);
        }
    }

    if (bf16_round) round_bf16_buf(dst, count * cols);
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
        dequantize_host_rows(type_, raw_ptr, dst, 1, cols_);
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
            dequantize_host_rows(type_, raw.data(), out, 1, cols_);
            if (bf16_round) round_bf16_buf(out, static_cast<size_t>(cols_));
            prev_r = r;
            prev_out = out;
        }
        if (local_reads) batch_read_rows.fetch_add(local_reads, std::memory_order_relaxed);
    };

    const unsigned hw = pool_ ? pool_->hw : std::max(1u, std::thread::hardware_concurrency());
    const size_t nthreads = ds41_engram_gather_threads(count, hw);
    if (nthreads <= 1) {
        process_range(0, count);
        note_uncached_bytes(batch_read_rows.load(std::memory_order_relaxed) * std::max<uint64_t>(4096, row_bytes_));
        return;
    }
    if (pool_) {
        std::unique_lock<std::mutex> try_lk(pool_->mu, std::try_to_lock);
        if (try_lk.owns_lock()) {
            const int want_pool = int(std::min<size_t>(32, std::max<size_t>(nthreads, std::min<size_t>(16, hw))));
            if (!pool_->cpu || pool_->cpu->threads() < int(nthreads)) {
                pool_->cpu = std::make_unique<CpuPool>(std::max(want_pool, int(nthreads)));
            }
            pool_->cpu->run(int(nthreads), [&](int tid) {
                const size_t lo = (count * size_t(tid)) / nthreads;
                const size_t hi = (count * size_t(tid + 1)) / nthreads;
                process_range(lo, hi);
            });
            note_uncached_bytes(batch_read_rows.load(std::memory_order_relaxed) * std::max<uint64_t>(4096, row_bytes_));
            return;
        }
    }
    std::exception_ptr err;
    std::mutex err_mu;
    auto run_slice = [&](size_t lo, size_t hi) {
        try {
            process_range(lo, hi);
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
        const size_t lo = (count * tid) / nthreads;
        const size_t hi = (count * (tid + 1)) / nthreads;
        pool.threads.emplace_back(run_slice, lo, hi);
    }
    run_slice(0, count / nthreads);
    for (auto & th : pool.threads) th.join();
    note_uncached_bytes(batch_read_rows.load(std::memory_order_relaxed) * std::max<uint64_t>(4096, row_bytes_));
    if (err) std::rethrow_exception(err);
}

}  // namespace tqllm
