#pragma once
// DeepSeek-V4.1 Engram rolling XOR hash and cross-platform positioned row reader (os::ReadFile).
#include "ds41_config.hpp"
#include "platform/os_file.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {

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
    size_t cache_bytes() const;
    size_t cache_capacity_rows() const;
    uint64_t cache_hits() const;
    uint64_t cache_misses() const;

    // Gather `count` rows into `dst` ([count * cols] FP32). Rows < 0 produce zeros.
    // Reads are sorted by row index for sequential NVMe locality.
    void gather_f32(const int64_t * rows, size_t count, float * dst, bool bf16_round = false) const;

private:
    struct RowCache;
    void gather_uncached_f32(const int64_t * rows, size_t count, float * dst, bool bf16_round) const;

    std::unique_ptr<os::ReadFile> file_;
    uint32_t type_ = 0;
    int cols_ = 0;
    int64_t num_rows_ = 0;
    uint64_t base_offset_ = 0;
    uint64_t row_bytes_ = 0;
    std::function<void(const std::vector<uint64_t> &, float *)> gather_;  // virtual row-gather callback (HF folders)
    mutable std::unique_ptr<RowCache> cache_;
};

}  // namespace tqllm
