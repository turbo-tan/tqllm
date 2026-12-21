#pragma once
// DeepSeek-V4.1 Engram rolling XOR hash and cross-platform positioned row reader (os::ReadFile).
#include "ds41_config.hpp"
#include "platform/os_file.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {

// Parallel worker thread count for uncached GGUF row gathers (`count` unique/sorted rows, `hw_threads` logical cores).
// Engages multi-threaded NVMe queue depth starting at 8 rows (covering short 1-64 token prompts and speculative verify)
// instead of serializing gathers < 256 rows at queue depth 1.
inline size_t ds41_engram_gather_threads(size_t count, unsigned hw_threads) noexcept {
    if (count < 8 || hw_threads <= 1) return 1;
    const size_t cap = count >= 512 ? 32 : 16;
    const size_t want = (count + 7) / 8;
    return std::min({cap, size_t(hw_threads), std::max<size_t>(2, want)});
}

// Stateless rolling XOR n-gram hash using `cfg`'s Engram tables (no copied arrays).
// `prev` holds up to (ngram_size - 1) tokens before `tok` (oldest first).
// Writes [engram_layers.size() * engram_cols] row indices to `out`.
void ds41_engram_hash_step(const Ds41Config & cfg, int32_t tok, const std::vector<int32_t> & prev,
                           std::vector<int64_t> & out);

// Whole-sequence hash in module-major layout: returns [engram_layers.size() * T * engram_cols] row indices,
// so each Engram module `e` owns the contiguous slice `[e * T * engram_cols, (e + 1) * T * engram_cols)`.
std::vector<int64_t> ds41_engram_hash_sequence(const Ds41Config & cfg, const std::vector<int32_t> & tokens);

// Cross-platform lazy 2-D GGUF row reader using os::ReadFile or virtual t.gather (never loads the full table).
// Optionally caches decoded exact FP32 rows in bounded host RAM using a CLOCK-frequency policy so hot n-grams
// avoid repeated random NVMe preads while staying bit-identical to uncached reads.
class Ds41RowReader {
public:
    Ds41RowReader();
    ~Ds41RowReader();
    Ds41RowReader(Ds41RowReader &&) noexcept;
    Ds41RowReader & operator=(Ds41RowReader &&) noexcept;
    Ds41RowReader(const Ds41RowReader &) = delete;
    Ds41RowReader & operator=(const Ds41RowReader &) = delete;

    void open(const GgufFile & g, const std::string & tensor_name);
    bool is_open() const { return file_ != nullptr || bool(gather_); }
    int cols() const { return cols_; }

    // Configure bounded in-RAM row cache (0 disables caching). Must be called after open().
    void set_cache_bytes(size_t bytes);
    // Configure periodic OS page-cache drop threshold for uncached file reads (0 = auto: 64 MiB on >= 1 GiB tables).
    void set_drop_period_bytes(uint64_t bytes);
    size_t cache_bytes() const;
    size_t cache_capacity_rows() const;
    uint64_t cache_hits() const;
    uint64_t cache_misses() const;
    uint64_t cache_drops() const;

    // Gather `count` rows into `dst` ([count * cols] FP32). Rows < 0 produce zeros.
    // Reads are sorted by row index for sequential NVMe locality.
    void gather_f32(const int64_t * rows, size_t count, float * dst, bool bf16_round = false) const;

private:
    struct RowCache;
    struct WorkerPool;
    void gather_uncached_f32(const int64_t * rows, size_t count, float * dst, bool bf16_round) const;
    void note_uncached_bytes(uint64_t bytes) const noexcept;

    std::unique_ptr<os::ReadFile> file_;
    uint32_t type_ = 0;
    int cols_ = 0;
    int64_t num_rows_ = 0;
    uint64_t base_offset_ = 0;
    uint64_t row_bytes_ = 0;
    std::function<void(const std::vector<uint64_t> &, float *)> gather_;  // virtual row-gather callback (HF folders)
    mutable std::unique_ptr<RowCache> cache_;
    mutable std::unique_ptr<WorkerPool> pool_;
};

}  // namespace tqllm
