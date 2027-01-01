#pragma once
// The selection half of QSA (sparse attention with a trained indexer), for any engine whose layers carry one (today
// Qwen4 / Flash-Next): the raw keys pooled into blocks of `ratio` positions, their norm / RoPE, block scores (each head's dot product
// rectified, then summed), radix top-k, and the selected positions. The attention over them is kv_qsa.cuh / KvFormat::
// attend_selected; QsaGather compacts the selected K/V rows first when part of the K/V lives in host memory.
// A model supplies its shape (ratio, budget, heads, dim, rotary, theta), the projected keys / queries and the two norms.
// The rule itself, for a CPU check: qsa_rules.hpp.
#include "kv_qsa.cuh"  // QsaDeviceSelection
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace tqllm_cuda {
// Keys and query are already normalized and rotated: [blocks][dim], [heads][dim].
// Rectify each head's dot product before summing its contribution to a block.
void qsa_score_bits(const float * pooled_keys, const float * query, uint32_t * scores, int blocks, int tokens, int first_position,
                    int ratio, cudaStream_t stream, int tc = -1, void * ws = nullptr, size_t ws_bytes = 0);
// out: [tokens][qsa_topk_stride(need_cap)]; part: the split path's workspace (tokens x kQsaTopkSplits x qsa_topk_stride x 8 B); path -1 picks as decode does, 0 one block per row, 1 split
constexpr int kQsaTopkSplits = 16;
// sorted keys per row: 1024 for up to 1024 blocks (budget 4092 at ratio 4), else 2048 (budget 8188)
constexpr int qsa_topk_stride(int need) { return need <= 1024 ? 1024 : 2048; }
void qsa_topk_bits(const uint32_t * scores, uint64_t * out, int blocks, int tokens, int first_position, int ratio, int need_cap,
                   cudaStream_t stream, uint64_t * part = nullptr, int path = -1);
void qsa_score_blocks(const float * pooled_keys, const float * query, float * scores,
                      int blocks, int heads, int dim, cudaStream_t);
// pooled_ring: block b of `pooled` at b % pooled_ring (0: linear)
void qsa_norm_rope_blocks(const float * pooled, const float * weight, float * normalized,
                          int first_block, int blocks, int ratio, int dim, int rotary,
                          float theta, float epsilon, cudaStream_t, int pooled_ring = 0);

// Raw indexer keys stay on device. Completed blocks are updated only when new
// keys make them complete; truncate invalidates later blocks for speculative rollback.
// Raw keys are read only while their block is being pooled, so they live in a ring of the newest cells (one append + two
// blocks + a rollback margin, grown on a larger append): 10-28 the full-context FP32 copy took ~1 GB of a 128K decode's VRAM.
// A pinned host mirror of every appended key serves a truncate further back than the ring (same values, any rollback).
// per cache: blocks [first, first + blocks) to pool (raw ring -> pooled) or to norm / RoPE (pooled -> normalized)
struct QsaBlockJobs {
    static constexpr int kMax = 128;
    int count = 0, first[kMax] = {}, blocks[kMax] = {}, ring[kMax] = {}, pring[kMax] = {};  // pring: the pooled ring (0: linear)
    const float * in[kMax] = {};
    float * out[kMax] = {};
};
class QsaRawKeyCache {
public:
    // ring: initial raw-key cells (0: min(max_cells, 4096 + 2 x ratio + kRollback))
    QsaRawKeyCache(int max_cells, int ratio, int dim, int ring = 0);
    // append + normalize_new of several caches (one per sequence; keys rows [off, off + tokens) of one buffer): the ring
    // copies in one launch, the pooling in one, the norm / RoPE in one. Per cache the same values as append + normalize_new.
    static void append_multi(const std::vector<QsaRawKeyCache *> & caches, const float * keys, const std::vector<int> & off,
                             const std::vector<int> & tokens, const float * weight, int rotary, float theta, float epsilon,
                             cudaStream_t stream);
    static void append_multi_dpos(const std::vector<QsaRawKeyCache *> & caches, const float * keys, const std::vector<int> & off,
                                  const std::vector<int> & tokens, const float * weight, int rotary, float theta, float epsilon,
                                  const int * d_pos, const std::vector<int> & max_pos, cudaStream_t stream);
    ~QsaRawKeyCache();
    QsaRawKeyCache(const QsaRawKeyCache &) = delete;
    QsaRawKeyCache & operator=(const QsaRawKeyCache &) = delete;
    void append(const float * keys, int tokens, cudaStream_t stream);
    void normalize_new(const float * weight, int rotary, float theta, float epsilon, cudaStream_t stream);
    void reserve_dpos(int max_tokens, cudaStream_t stream);
    void append_norm_dpos(const float * keys, int tokens, const float * weight, int rotary, float theta, float epsilon,
                          const int * d_pos, int max_pos, cudaStream_t stream);
    void advance_dpos(int tokens) { size_ += tokens; normalized_blocks_ = size_ / ratio_; }
    void truncate(int cells);
    int size() const { return size_; }
    int complete_blocks() const { return size_ / ratio_; }
    const float * raw() const { return raw_; }
    const float * host_raw() const { return host_raw_; }
    size_t host_bytes() const { return host_raw_ ? size_t(max_cells_) * size_t(dim_) * sizeof(float) : 0; }
    const float * pooled() const { return pooled_; }  // block b at (b % pooled_ring()) x dim
    int pooled_ring() const { return pooled_ring_; }
    const float * normalized() const { return normalized_; }

    int ring() const { return ring_; }
    int dim() const { return dim_; }
    int ratio() const { return ratio_; }
    int max_cells() const { return max_cells_; }
    int normalized_blocks() const { return normalized_blocks_; }
    // the first `cells` cells as host rows (a kept conversation's state): raw keys [cells][dim], pooled [cells / ratio][dim],
    // normalized [min(normalized_blocks, cells / ratio)][dim]; queued on `stream` (pinned destinations: no host wait)
    void export_cells(int cells, float * raw, float * pooled, float * normalized, cudaStream_t stream) const;
    // an empty cache takes those rows back: the same raw ring tail, host mirror, pooled and normalized blocks as the cache
    // that wrote them had after a truncate to `cells` (the same keys and selections from there on)
    void import_cells(int cells, int normalized_blocks, const float * raw, const float * pooled, const float * normalized, cudaStream_t stream);
    // the same from another cache's first `cells` cells (a kept sequence grown to a larger capacity): its host mirror, or
    // without one its ring, which then holds every cell from 0; the other cache's queued copies must have landed
    void import_from(const QsaRawKeyCache & other, int cells, cudaStream_t stream);
    static constexpr int kRollback = 64;  // cells a truncate may go back (a verify block is <= 8)

private:
    void reserve_ring(int cells, cudaStream_t stream);
    void reserve_pooled(int blocks, cudaStream_t stream);
    // append / normalize_new with the ring copies and the kernels recorded instead of issued
    void append_deferred(const float * keys, int tokens, std::vector<std::pair<const float *, float *>> & runs, std::vector<size_t> & bytes,
                         QsaBlockJobs & pools, cudaStream_t stream);
    void normalize_deferred(QsaBlockJobs & norms);
    // pooled blocks are read only to normalize them once: a ring of the blocks not yet normalized (it grows to a prefill
    // chunk's blocks), not max_cells / ratio of them (3090 VRAM account 11-19: 58 MB at 32K, 203 MB at 128K)
    int max_cells_, ratio_, dim_, size_ = 0, ring_ = 0, pooled_ring_ = 0;
    float * raw_ = nullptr;
    float * host_raw_ = nullptr;  // pinned, max_cells x dim
    float * pooled_ = nullptr;
    float * normalized_ = nullptr;
    int normalized_blocks_ = 0;
};

// Persistent scratch for one stream. Input scores cover complete ratio-sized blocks; the
// incomplete tail is selected first. Output positions are logical sequence positions.
class QsaSelector {
public:
    QsaSelector(int max_cells, int ratio, int top_k);
    ~QsaSelector();
    QsaSelector(const QsaSelector &) = delete;
    QsaSelector & operator=(const QsaSelector &) = delete;
    int select(const float * block_scores, int cells, int query_position,
               int32_t * positions, uint8_t * valid, cudaStream_t stream);

private:
    int max_cells_, ratio_, top_k_;
    uint64_t * keys_ = nullptr;
    uint64_t * sorted_ = nullptr;
    void * temp_ = nullptr;
    size_t temp_bytes_ = 0;
};


// Flat all-device BF16 KV baseline. Invalid selected entries are zero-filled;
// attention must still apply the returned validity mask.
void qsa_gather_flat_bf16(const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                          const QsaDeviceSelection & selected, __nv_bfloat16 * gathered_keys,
                          __nv_bfloat16 * gathered_values, int cells, int heads, int dim, cudaStream_t);
// y[i][r] = sum_j w[r0 + r][j] * x[i][j] for n rows of x [n][hidden] (hidden % 256 == 0), y [n][rows] FP32 Each row by itself in a fixed
// order: a verify row projects to the bits of its one-token step.
void qsa_project(const __half * x, const __half * w, float * y, int r0, int rows, int n, int hidden, cudaStream_t);
// row positions[i] of a K/V plane (row_bytes per position, a multiple of 8) to row i of out; every position must be valid
void qsa_gather_rows(const void * plane, const int32_t * positions, int count, int row_bytes, void * out, cudaStream_t);
void qsa_attention_selected(const float * query, const __nv_bfloat16 * gathered_keys,
                            const __nv_bfloat16 * gathered_values, const uint8_t * valid,
                            float * output, int width, int heads, int kv_heads, int dim, cudaStream_t);

// Scratch for selecting a chunk of queries at once; one instance can serve every layer on one stream.
class QsaBatchScratch {
public:
    QsaBatchScratch(int max_queries, int max_cells, int ratio, int top_k);
    ~QsaBatchScratch();
    QsaBatchScratch(const QsaBatchScratch &) = delete;
    QsaBatchScratch & operator=(const QsaBatchScratch &) = delete;
    int max_queries, max_blocks, width_cap;
    float * query = nullptr;
    uint64_t * keys = nullptr;
    uint64_t * sorted = nullptr;
    uint64_t * topk_part = nullptr;
    int * offsets = nullptr;
    void * temp = nullptr;
    size_t temp_bytes = 0;
    int32_t * positions = nullptr;  // [max_queries][width_cap]
    uint8_t * valid = nullptr;
    int topk_stride = 1024;  // sorted keys per query (qsa_topk_stride)
    // lean: only the top-k path can run (every query needs <= 2048 blocks and the context has that many): keys holds 32-bit
    // score bits and sorted topk_stride keys per query, no sort temp; full() switches to the full-sort buffers (TQLLM_DEBUG=qsa_check)
    bool lean = false;
    void full();
};

// Selected attention reading K/V cells in place (no gather): query/output [tokens][heads][dim], selection rows
// [tokens][width]; token t sees cells below first_cells + t. Same arithmetic as gather + qsa_attention_selected.
// Indexer block scores packed as sort keys (score bits | inverted block) for each of `tokens` queries; fixed = 1 the
// 4-head x 128 kernel, 0 the generic one (bit-identical keys), -1 the default (fixed).
void qsa_score_pack(const float * pooled_keys, const float * query, uint64_t * keys, int blocks, int first_position, int ratio,
                    int heads, int dim, int tokens, cudaStream_t stream, int fixed = -1);

// Single-sequence text path. The caller supplies projected raw indexer keys
// and query; output is borrowed until the next select on this instance.
class QsaIndexer {
public:
    QsaIndexer(int max_cells, int ratio, int top_k, int heads, int dim, int rotary,
               float theta, float epsilon);
    ~QsaIndexer();
    QsaIndexer(const QsaIndexer &) = delete;
    QsaIndexer & operator=(const QsaIndexer &) = delete;
    void append(const float * raw_keys, int tokens, const float * key_norm, cudaStream_t stream);
    void reserve_dpos(int max_tokens, cudaStream_t stream) { keys_.reserve_dpos(max_tokens, stream); }
    const float2 * prepare_rope(int max_pos, cudaStream_t stream);
    void append_dpos(const float * raw_keys, int tokens, const float * key_norm, const int * d_pos, int max_pos, cudaStream_t stream);
    void advance_dpos(int tokens) { keys_.advance_dpos(tokens); }
    // append for several indexers of one layer (the same shape), raw key rows [off, off + tokens) each
    static void append_multi(const std::vector<QsaIndexer *> & indexers, const float * raw_keys, const std::vector<int> & off,
                             const std::vector<int> & tokens, const float * key_norm, cudaStream_t stream);
    static void append_multi_dpos(const std::vector<QsaIndexer *> & indexers, const float * raw_keys, const std::vector<int> & off,
                                  const std::vector<int> & tokens, const float * key_norm, const int * d_pos,
                                  const std::vector<int> & max_pos, cudaStream_t stream);
    void truncate(int cells) { keys_.truncate(cells); }
    QsaRawKeyCache & keys() { return keys_; }
    const QsaRawKeyCache & keys() const { return keys_; }
    QsaDeviceSelection select(const float * raw_query, const float * query_norm,
                              int query_position, cudaStream_t stream);
    // Queries at first_position .. first_position + tokens - 1 in one pass; rows of the result are strided by its width.
    QsaDeviceSelection select_batch(const float * raw_queries, const float * query_norm, int first_position,
                                    int tokens, QsaBatchScratch & scratch, cudaStream_t stream);
    QsaDeviceSelection select_batch_dpos(const float * raw_queries, const float * query_norm, const int * d_pos,
                                         int max_pos, int tokens, QsaBatchScratch & scratch, cudaStream_t stream);
    QsaDeviceSelection select_batch_tree_dpos(const float * raw_queries, const float * query_norm, const float * raw_keys_saved,
                                              const int * d_pos, const int * d_dep, const int * d_par, const float * key_norm,
                                              int max_pos, int tokens, QsaBatchScratch & scratch, cudaStream_t stream);
    int size() const { return keys_.size(); }
    int max_cells() const { return max_cells_; }

private:
    void ensure_select();
    QsaRawKeyCache keys_;
    std::unique_ptr<QsaSelector> selector_;
    int max_cells_, ratio_, top_k_, heads_, dim_, rotary_;
    float theta_, epsilon_;
    float * query_ = nullptr;
    float * scores_ = nullptr;
    int32_t * positions_ = nullptr;
    uint8_t * valid_ = nullptr;
};

// Selected K/V rows copied into one compact device buffer before decode attention, when part of the K/V lives in host
// memory (TQFN_KV_HOST): every selected row is read once, in wide loads, instead of once per query head by the attention
// kernel over PCIe. Positions are renumbered in the same order with the same causal cut, so the attention result is
// identical to reading the rows in place.
// qsa_gather_set_scan(true): gathers made afterwards mark the selected cells with a pass over every cell (flags, scan,
// one warp per cell: the first version; A/B and benches). Default: O(selected) marking, the same rows for every pick.
void qsa_gather_set_scan(bool on);
class QsaGather {
public:
    // cache_rows > 0: rows of cells below run()'s host_cells stay in a 4-way set-associative LRU device cache between calls
    // max_rows > 0: the compact buffers are allocated now for calls up to that many selections (tokens x width), so a call
    // inside CUDA graph capture never allocates; max_cells likewise sizes the cell maps for the longest context
    // shared: the per-call buffers (cell marks / map, compact K / V rows, positions) are one set for every shared gather
    // of the process (decode runs the layers one after another on one stream; 12 x 34 MB at 8 x 2051 rows); the row cache
    // stays per gather
    QsaGather(int max_cells, size_t row_bytes, int cache_rows = 0, int max_rows = 0, bool shared = false)
        : QsaGather(max_cells, row_bytes, row_bytes, cache_rows, max_rows, shared) {}
    QsaGather(int max_cells, size_t row_k_bytes, size_t row_v_bytes, int cache_rows = 0, int max_rows = 0, bool shared = false);
    ~QsaGather();
    QsaGather(const QsaGather &) = delete;
    QsaGather & operator=(const QsaGather &) = delete;
    // positions / valid [tokens][width]; query t sees cells below first_cells + t; keys / values: row_k_bytes / row_v_bytes per cell.
    // Every valid pick below its cut gets a compact row index in positions() (-1 otherwise); distinct cells get distinct rows
    // holding the cell's K / V row (their order is not the cell order)
    void reset_cache(const void * keys, cudaStream_t stream);
    void run(const int32_t * positions, const uint8_t * valid, int tokens, int width, int first_cells,
             const void * keys, const void * values, cudaStream_t stream, int host_cells = 0, int written_from = INT_MAX,
             const int * d_pos = nullptr, int d_pos_add = 1);
    // the shared per-call rows back to max_rows when larger (a long prompt's prefill grew them): frees device memory for
    // the expert bank refill; never inside graph capture. Returns the bytes freed: when not 0, captured graphs that read the
    // old rows must be dropped (the caller bumps the K/V epoch)
    static size_t shrink_shared(int max_rows);
    static int shared_rows();
    int scratch_rows() const;
    int scratch_cells() const;
    void reserve_scratch(int max_cells, int max_rows, cudaStream_t stream = nullptr);
    struct Stats { uint64_t host_rows = 0, cache_hits = 0; };  // rows of host cells copied, of those served by the cache
    Stats stats() const;
    const void * keys() const;
    const void * values() const;
    const int32_t * positions() const;  // [tokens][width], -1 for rows the attention skips
    struct Scratch;

private:
    size_t row_k_bytes_ = 0, row_v_bytes_ = 0;
    Scratch * sc_ = nullptr; std::unique_ptr<Scratch> own_;
    int cache_rows_ = 0; int * tag_ = nullptr; uint32_t * stamp_ = nullptr; void * ck_ = nullptr; void * cv_ = nullptr;
    unsigned long long * counters_ = nullptr;  // [0..1] host rows / cache hits; [2] packed cache_epoch + miss_count
    const void * cached_keys_ = nullptr; int cached_below_ = 0;  // the K/V the cache holds rows of, cells it may hold
    int replay_below_ = 0;  // cells a captured graph may cache when it is replayed; survives reset_cache()
};

}  // namespace tqllm_cuda
