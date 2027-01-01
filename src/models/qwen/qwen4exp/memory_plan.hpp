#pragma once
// Flash-Next start-up memory plan as pure functions (no CUDA): what a full context keeps beside the expert banks, the
// slots=auto expert slot count and its tiers, the draft count once the slots are known, and the full-context fit check.
// fn_engine_load.cpp measures free memory and the one-sequence state on the device and calls these; tests/memory_plan.cpp
// pins them with the numbers of real starts (3090 128K, 3090 --np 8, GB10).
#include "models/qwen/qwen4exp/decode_rules.hpp"
#include "models/qwen/qwen4exp/prefill_plan.hpp"
#include "experts/expert_bank_plan.hpp"
#include "core/device_free.hpp"
#include "core/env_flags.hpp"
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <vector>

namespace tqllm::flashnext {

constexpr size_t kMiB = size_t(1) << 20;

// QSA host K/V gather (#241): rows per query (2048 picked cells + 4 sinks + the query's own - 1), and the queries one
// decode step gathers at most (an MTP / DFlash2 verify block). The shared per-call rows are sized for decode; a long
// prompt's prefill slices (qsa_host_gather_slice, up to 64 queries) grow them while the expert banks are lent, and they
// shrink back to this before the banks refill: kept at the prefill size they held 780 MB of a 16 GB card's banks, and a
// 119K prompt after a 45K one was refused ("12115 MB needed, 11731 MB free after releasing 40 banks").
constexpr int kQsaGatherRowsPerQuery = 2048 + 4 - 1;
constexpr int kQsaGatherDecodeQueries = 16;
constexpr int kQsaGatherCacheRows = 16384;
inline int qsa_gather_rows(int queries) {
    if (queries <= 0) return 0;
    if (queries > INT_MAX / kQsaGatherRowsPerQuery) return INT_MAX;
    return queries * kQsaGatherRowsPerQuery;
}
inline bool qsa_add_mul(size_t & acc, size_t count, size_t stride) {
    if (stride && count > (SIZE_MAX - acc) / stride) return false;
    acc += count * stride;
    return true;
}
// Keep headroom left free beside a host K/V gather allocation (#538): at least the bank refill keep (512 MiB small card,
// 256 MiB large), the QSA prefill kernel reserve (384/512 MiB or explicit --prefill-reserve-mb), and on non-small discrete
// cards at least 768 MiB (3 x 256 MiB, matching regrow_keep's base so 24 GB / --split layer cards do not dip below it).
inline size_t qsa_gather_keep_bytes(bool small_card, bool reserve_set, long reserve_mb, bool mma_m16n8 = true,
                                    bool unified_memory = false) {
    const size_t base = std::max(bank_tier_keep_bytes(small_card, false),
                                 select_prefill_reserve_bytes(reserve_set, reserve_mb, true, mma_m16n8));
    const size_t discrete_floor = (!small_card && !unified_memory) ? size_t(3) * bank_tier_keep_bytes(false, false) : 0;
    return std::max(base, discrete_floor);
}
// Largest qsa_host_gather_slice used for a batch of `nb` queries (decode stays at kQsaGatherDecodeQueries).
inline int qsa_host_gather_max_slice(int nb) {
    if (nb < 32) return std::max(kQsaGatherDecodeQueries, nb);
    const int first = qsa_host_gather_slice(nb);
    return std::max(first, qsa_host_gather_slice(nb - first));
}
// Shared trunk scratch can be reused without allocating only when a trunk gather exists AND its rows cover init_rows.
inline bool qsa_gather_shared_ready(bool shared, bool has_trunk_gather, int existing_shared_rows,
                                    int decode_rows, int slice_queries = kQsaGatherDecodeQueries) {
    const int init_rows = std::max(std::max(0, decode_rows), qsa_gather_rows(slice_queries));
    return shared && has_trunk_gather && existing_shared_rows >= init_rows;
}
// Device bytes a new host K/V gather allocates (#538), including QsaGather's non-K/V metadata (tag_+claim_ per cached row,
// pos+list per scratch row, flags+map per cell when !shared_ready). Callers pass init_rows directly to QsaGather when
// !shared_ready so the first prefill gather (shared or MTP) does not allocate and immediately retire decode rows; if a
// smaller shared buffer already exists, it stays retired so charging init_rows covers growth + retired bytes. Returns
// SIZE_MAX on overflow.
inline size_t qsa_gather_alloc_bytes(size_t row_bytes, int cache_rows, int decode_rows, bool shared_ready,
                                     int slice_queries = kQsaGatherDecodeQueries, int max_cells = 0) {
    size_t bytes = 0;
    const size_t c_rows = size_t(std::max(0, cache_rows));
    if (!qsa_add_mul(bytes, c_rows, row_bytes) || !qsa_add_mul(bytes, c_rows, 2 * sizeof(int))) return SIZE_MAX;
    if (!shared_ready) {
        const size_t rows_added = size_t(std::max(std::max(0, decode_rows), qsa_gather_rows(slice_queries)));
        if (!qsa_add_mul(bytes, rows_added, row_bytes) ||
            !qsa_add_mul(bytes, rows_added, sizeof(int32_t) + sizeof(int)) ||
            !qsa_add_mul(bytes, size_t(std::max(0, max_cells)), 2 * sizeof(int)))
            return SIZE_MAX;
    }
    return bytes;
}
inline bool qsa_gather_fits(size_t free_bytes, size_t row_bytes, int cache_rows, int decode_rows,
                            bool shared_ready, size_t keep_bytes, int slice_queries = kQsaGatherDecodeQueries,
                            int max_cells = 0) {
    const size_t need = qsa_gather_alloc_bytes(row_bytes, cache_rows, decode_rows, shared_ready, slice_queries, max_cells);
    return row_bytes > 0 && need != SIZE_MAX && free_bytes >= need && free_bytes - need >= keep_bytes;
}
// Prefill-plan peak for host K/V gathers (#538): one shared prefill scratch sized for slice_queries + cell maps, plus
// each attention layer's row cache and tag/claim metadata (e.g. ~580 MiB for 10 trunk layers, ~612 MiB for 11).
inline size_t qsa_gather_plan_bytes(int attn_layers, size_t row_bytes, int cache_rows, int max_cells,
                                    int slice_queries = 64) {
    if (attn_layers <= 0 || !row_bytes || cache_rows <= 0) return 0;
    const int dec_rows = qsa_gather_rows(kQsaGatherDecodeQueries);
    size_t total = qsa_gather_alloc_bytes(row_bytes, cache_rows, dec_rows, false, slice_queries, max_cells);
    if (total == SIZE_MAX) return SIZE_MAX;
    if (attn_layers > 1) {
        const size_t rest = qsa_gather_alloc_bytes(row_bytes, cache_rows, dec_rows, true, slice_queries, max_cells);
        if (rest == SIZE_MAX || !qsa_add_mul(total, size_t(attn_layers - 1), rest)) return SIZE_MAX;
    }
    return total;
}
// Remaining device bytes trunk host K/V gathers may still allocate for a prefill plan (#538): unbuilt trunk attention
// layers pay their row cache + tag/claim metadata, and shared scratch (rows + pos/list, plus flags/map when no trunk
// gather exists yet) is paid when no trunk gather exists or shared_rows < need_rows. The turn grid plan (`grid`) counts
// every trunk layer and fresh shared scratch so server grid constants do not drift (#271). Returns SIZE_MAX on overflow.
inline size_t qsa_gather_remaining_bytes(int trunk_attn_layers, int built_trunk_layers, int shared_rows,
                                         size_t row_bytes, int cache_rows, int max_cells,
                                         int slice_queries = 64, bool grid = false) {
    if (trunk_attn_layers <= 0 || !row_bytes || cache_rows <= 0) return 0;
    const int dec_rows = qsa_gather_rows(kQsaGatherDecodeQueries);
    const int need_rows = std::max(dec_rows, qsa_gather_rows(slice_queries));
    const int built = grid ? 0 : std::clamp(built_trunk_layers, 0, trunk_attn_layers);
    const int unbuilt = trunk_attn_layers - built;
    const bool need_shared = grid || built == 0 || shared_rows < need_rows;
    size_t total = 0;
    if (unbuilt > 0) {
        const size_t cache_one = qsa_gather_alloc_bytes(row_bytes, cache_rows, dec_rows, true, slice_queries, max_cells);
        if (cache_one == SIZE_MAX || !qsa_add_mul(total, size_t(unbuilt), cache_one)) return SIZE_MAX;
    }
    if (need_shared) {
        const size_t scratch = qsa_gather_alloc_bytes(row_bytes, 0, dec_rows, false, slice_queries,
                                                      built == 0 ? max_cells : 0);
        if (scratch == SIZE_MAX || total > SIZE_MAX - scratch) return SIZE_MAX;
        total += scratch;
    }
    return total;
}
// Rounded capacity matching DecodeModel's kv_capacity plus headroom for full-step decode / tree verify cells.
inline int qsa_host_gather_max_cells(int kv_cap, int kv_cap_full) noexcept {
    const int64_t cap = std::max<int64_t>(0, std::max(kv_cap, kv_cap_full));
    const int64_t aligned = ((cap + 1023) / 1024) * 1024;
    const int64_t total = aligned + int64_t(2) * kFullStepMaxN;
    return total > INT_MAX ? INT_MAX : int(total);
}
inline int qsa_host_gather_need_cells(int base_pos, int cut_add, int tokens) noexcept {
    const int64_t total = int64_t(base_pos) + int64_t(cut_add) + int64_t(tokens) - 1;
    return total <= 0 ? 0 : (total > INT_MAX ? INT_MAX : int(total));
}
// Whether growing an existing gather's cell maps and/or row scratch leaves keep_bytes free (no row cache re-charge).
inline bool qsa_gather_growth_fits(size_t free_bytes, size_t row_bytes, int cur_cells, int need_cells,
                                   int cur_rows, int need_rows, size_t keep_bytes) {
    const bool grow_cells = cur_cells < need_cells;
    const bool grow_rows = cur_rows < need_rows;
    if (!grow_cells && !grow_rows) return true;
    const size_t rows = grow_rows ? size_t(std::max(0, need_rows)) : 0;
    const size_t cells = grow_cells ? size_t(std::max(0, need_cells)) : 0;
    size_t need = 0;
    if (!qsa_add_mul(need, rows, row_bytes) ||
        !qsa_add_mul(need, rows, sizeof(int32_t) + sizeof(int)) ||
        !qsa_add_mul(need, cells, 2 * sizeof(int)))
        return false;
    return row_bytes > 0 && free_bytes >= need && free_bytes - need >= keep_bytes;
}
// Whether an existing gather's pre-allocated cells, scratch rows, and validated cache epoch can serve a d_pos
// (graph-capture) call without allocating or reading stale cache tags.
inline bool qsa_gather_dpos_ready(int scratch_cells, int need_cells, int scratch_rows, int nb, int width,
                                  bool epoch_ok) noexcept {
    return epoch_ok && nb > 0 && width > 0 && need_cells > 0 && scratch_cells >= need_cells &&
           int64_t(scratch_rows) >= int64_t(nb) * int64_t(width);
}
// Whether attention_core resets a stale HostGatherEpoch before running QsaGather: allowed on any non-capturing call
// (including eager DFlash2 tree steps where d_pos != nullptr), forbidden inside CUDA graph capture.
inline bool qsa_gather_should_eager_reset(bool want_gather, bool has_gather, bool epoch_ok, bool capturing) noexcept {
    return want_gather && has_gather && !epoch_ok && !capturing;
}
// Headroom reserved for an enabled MTP bank that has not yet been restored so trunk refills and short-piece bank builds
// do not claim its VRAM first (#538). Returns 0 when MTP is absent, already ready, or has no layout.
inline size_t mtp_pending_reserve_bytes(bool enabled, bool ready, bool has_layout, size_t mtp_bank_bytes) noexcept {
    if (!enabled || ready || !has_layout || !mtp_bank_bytes) return 0;
    return prefill_add_sat(mtp_bank_bytes, kExpertBankMaxPadding);
}
// Whether refill_borrowed() keeps its BankLedger for retry instead of dropping remaining borrowed layers:
// while catch-up is pending, or while an enabled MTP bank is still unbuilt and layers remain unfilled.
inline bool keep_refill_ledger(bool before_catchup, bool has_unfilled, bool mtp_still_pending) noexcept {
    return has_unfilled && (before_catchup || mtp_still_pending);
}
// Defer refill_borrowed() before return_device_memory(), refill_rebuilds(), and trim_default_mempool() when a previous
// post-prefill refill stalled on pending MTP and free VRAM has not grown since.
inline bool should_defer_refill(bool before_catchup, size_t mtp_pending, size_t wait_free, size_t cur_free) noexcept {
    return !before_catchup && mtp_pending > 0 && wait_free > 0 && cur_free <= wait_free;
}
// Skip tearing down decode-built banks while pending MTP still blocks refilling them.
inline bool should_run_refill_rebuilds(bool before_catchup, size_t mtp_pending) noexcept {
    return before_catchup || mtp_pending == 0;
}
// Queries per slice through the gather rows that exist, when the rows for a full slice do not fit (0: none, read in place).
// KvSelected::block keeps the whole block's kernel, so the result does not depend on the slice size.
inline int qsa_gather_small_slice(int scratch_cells, int need_cells, int scratch_rows, int rows_per_query) noexcept {
    if (rows_per_query <= 0 || scratch_cells < need_cells) return 0;
    return std::min(scratch_rows / rows_per_query, kQsaGatherDecodeQueries);
}
// First cell this block rewrote, for the row cache (run() empties a cache that holds cells at or above it): 0 empties it
// (stale stamp). The block's K/V is written before its first slice, so later slices keep what the first one cached.
inline int qsa_gather_written_from(bool epoch_ok, bool gathered, int pos, int n) noexcept {
    return gathered ? pos + n : epoch_ok ? pos : 0;
}
// Per-layer cache validation record for shared host_gathers() (#538): tracks kv_epoch, owning Checkpoint pointer,
// K-plane pointer, and whether a newly constructed gather still has empty tags (-1). Prevents another Engine instance
// (both starting at kv_epoch == 0) or another --np slot from reading stale cached rows on a d_pos step.
struct HostGatherEpoch {
    uint64_t epoch = UINT64_MAX;
    const void * owner = nullptr;
    const void * keys = nullptr;
    bool fresh_empty = false;
    bool ok(uint64_t kv_epoch, const void * cur_owner, const void * cur_keys) const noexcept {
        return epoch == kv_epoch && owner == cur_owner && (fresh_empty || keys == cur_keys);
    }
    void mark_fresh(uint64_t kv_epoch, const void * cur_owner) noexcept {
        epoch = kv_epoch;
        owner = cur_owner;
        keys = nullptr;
        fresh_empty = true;
    }
    void mark_reset(uint64_t kv_epoch, const void * cur_owner, const void * cur_keys) noexcept {
        epoch = kv_epoch;
        owner = cur_owner;
        keys = cur_keys;
        fresh_empty = false;
    }
    void bind_keys(uint64_t kv_epoch, const void * cur_owner, const void * cur_keys) noexcept {
        if (epoch == kv_epoch && owner == cur_owner && fresh_empty) {
            keys = cur_keys;
            fresh_empty = false;
        }
    }
    void clear() noexcept {
        epoch = UINT64_MAX;
        owner = nullptr;
        keys = nullptr;
        fresh_empty = false;
    }
};
// Keep threshold passed to qsa_gather_mtp_action so shrinking/releasing gathers honors both the gather reserve and
// can_refill_lent_bytes's spare + kExpertBankMaxPadding requirement.
inline size_t qsa_gather_mtp_keep_bytes(size_t keep_bytes, size_t spare_bytes) noexcept {
    const size_t padded = spare_bytes <= SIZE_MAX - kExpertBankMaxPadding
        ? spare_bytes + kExpertBankMaxPadding : SIZE_MAX;
    return std::max(keep_bytes, padded);
}
// Before restoring the MTP bank between chunks: shrink oversized shared prefill gather rows back to decode size first
// (preserving all per-layer row caches); release all gathers only if restoring MTP would still dip below keep_bytes.
enum class GatherReclaim { None, ShrinkShared, ReleaseAll };
inline GatherReclaim qsa_gather_mtp_action(size_t free_bytes, size_t mtp_bank_bytes, size_t keep_bytes,
                                           int shared_rows, int decode_rows, bool has_gathers) {
    if (free_bytes >= mtp_bank_bytes && free_bytes - mtp_bank_bytes >= keep_bytes) return GatherReclaim::None;
    if (shared_rows > decode_rows) return GatherReclaim::ShrinkShared;
    if (has_gathers) return GatherReclaim::ReleaseAll;
    return GatherReclaim::None;
}
// The largest prefill chunk (tokens); fn_engine_prefill.cpp plans chunks up to it.
constexpr int kPrefillChunkMax = 32768;
// Rows of one attention K/V buffer the plan keeps on the device when old K/V moves to host memory: the decode window
// (2 x kv_host_keep, what context_keep counts as device state) plus the prefill chunk being written. A buffer is made
// before the chunk is known, so it takes the largest one; this is its device share (kv_page_on_device).
inline size_t kv_device_rows(size_t kv_keep, int chunk = kPrefillChunkMax) { return 2 * kv_keep + size_t(chunk); }
// The host K/V gathers (fn_layers.hpp host_gathers) in a prefill plan: made for K/V buffers with pages on the host, so a
// request's plan counts them until they are built. The turn grid's plan (`grid`) counts them always: the grid and its
// selection block are constants of the server and must not follow what an earlier request left on the device. RTX 5080
// 16 GB, Qwen4-35B-A3B at 128K: grid 24576 / block 2048 became 28672 / 512 once they were built, so a turn resumed at
// 24576 was off the new grid and read a 4096-token chunk of its own first (#271).
inline bool plan_counts_gathers(bool kv_host, bool qsa, size_t cap, size_t kv_keep, bool built, bool grid = false) {
    return kv_host && qsa && cap > 2 * kv_keep && (grid || !built);
}
// Pinning a table that the CPU can read too (the per-layer token embedding) is optional: only beside `keep`.
inline bool optional_pin_fits(size_t table, size_t available, size_t keep) {
    return available >= table && available - table >= keep;
}
// Binary MiB/GiB formatting matching host/VRAM logs (release_gpu_embd_if_loaded, context_keep).
inline void format_binary_bytes(char * dst, size_t n, size_t bytes) {
    constexpr size_t kGiB = kMiB * 1024;
    if (bytes >= kGiB)
        std::snprintf(dst, n, "%.1f GiB", double(bytes) / double(kGiB));
    else
        std::snprintf(dst, n, "%.0f MiB", double(bytes) / double(kMiB));
}
// No percentage here: the cost differs between cards.
inline constexpr const char * kPleHostGatherFallback = "using host gather";

// Unconditional warning text when an optional GPU table (PLE, token_embd) is not mapped due to headroom.
// Avoids the word "skip" so tools/gate.sh does not treat deliberate refusal test output as a skipped test.
inline std::string format_gpu_table_skip_warning(const char * label, size_t table_bytes, size_t avail_bytes,
                                                 size_t keep_bytes, const char * fallback,
                                                 const char * avail_label = "avail") {
    char tb[32], ab[32], kb[32], buf[384];
    format_binary_bytes(tb, sizeof(tb), table_bytes);
    format_binary_bytes(ab, sizeof(ab), avail_bytes);
    format_binary_bytes(kb, sizeof(kb), keep_bytes);
    std::snprintf(buf, sizeof(buf),
                  "tqllm: warning: %s not mapped to GPU (%s table, %s %s, %s kept); %s\n",
                  label && *label ? label : "table", tb, ab,
                  avail_label && *avail_label ? avail_label : "avail", kb,
                  fallback && *fallback ? fallback : "using host fallback");
    return std::string(buf);
}
// Unconditional warning text when an eligible table was not warmed into RAM before GPU mapping.
inline std::string format_gpu_table_unwarmed_warning(const char * label, size_t table_bytes, size_t avail_bytes,
                                                     const char * fallback) {
    char tb[32], ab[32], buf[384];
    format_binary_bytes(tb, sizeof(tb), table_bytes);
    format_binary_bytes(ab, sizeof(ab), avail_bytes);
    std::snprintf(buf, sizeof(buf),
                  "tqllm: warning: %s not mapped to GPU (%s table not warmed in RAM, %s avail); %s\n",
                  label && *label ? label : "table", tb, ab,
                  fallback && *fallback ? fallback : "using host fallback");
    return std::string(buf);
}
// One K/V buffer: the bytes of a row, what it holds on the device now, and its mapping page (0: not known).
struct KvHeld { size_t row_bytes, device_bytes, page = 0; };
// Whether `rows` rows of every buffer fit `room` more bytes, counted in the pages they are mapped in (no rounding allowance).
inline bool kv_rows_fit_pages(size_t rows, size_t room, const std::vector<KvHeld> & bufs) {
    size_t grow = 0;
    for (const auto & b : bufs) {
        if (!b.page) return false;
        const size_t need = (rows * b.row_bytes + b.page - 1) / b.page * b.page;
        grow += need > b.device_bytes ? need - b.device_bytes : 0;
    }
    return grow <= room;
}
// The K/V rows of one request a multi-chunk prompt keeps on the device (#241): the planned share, plus as many more of the
// request's `want` rows (prompt + reply, within the sequence's capacity) as the leftover room holds (`spare`: what is free
// once the first chunk has every buffer of the plan at its peak - banks left, arena, chunk buffers, staging - less the
// kernels' own scratch, the sized plan's workspace).
// Each buffer costs what it still has to grow, the share's own unmapped pages included (set_share maps them at once): a
// resumed prompt's old rows may have come back past the share in some buffers and not in others, and what one holds more
// does not make room in the next. `round_bytes`: what page rounding can add. The whole request fitting keeps all of it on the device (no K/V read over PCIe during the prefill); otherwise the oldest rows
// stream to host memory past the share. No cliff: one row of room less is at most one row less.
inline size_t kv_plan_device_rows(size_t want, size_t share_rows, size_t spare, const std::vector<KvHeld> & bufs, size_t round_bytes) {
    if (want <= share_rows || bufs.empty()) return std::min(want, share_rows);
    if (kv_rows_fit_pages(want, spare, bufs)) return want;  // a few rows short only by the rounding allowance (#538)
    const size_t room = spare > round_bytes ? spare - round_bytes : 0;
    const auto fits = [&](size_t rows) {
        size_t grow = 0;
        for (const auto & b : bufs) {
            const size_t need = rows * b.row_bytes;
            grow += need > b.device_bytes ? need - b.device_bytes : 0;
        }
        return grow <= room;
    };
    size_t lo = share_rows, hi = want;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo + 1) / 2;
        if (fits(mid)) lo = mid; else hi = mid - 1;
    }
    return lo;
}
// The rows of each buffer the device can hold while the next chunk of a long prompt runs, when the request does not fit:
// what the buffers hold now plus the free memory, less the kernels' own scratch and the page rounding; at most `most`
// (the plan's rows). Below what they hold now when the free memory is under that scratch.
inline size_t kv_chunk_device_rows(size_t most, const std::vector<KvHeld> & bufs, size_t free, size_t headroom) {
    size_t row = 0, have = free, keep = headroom;
    for (const auto & b : bufs) { row += b.row_bytes; have += b.device_bytes; keep += b.page; }
    return row ? std::min(most, have > keep ? (have - keep) / row : 0) : most;
}
// The cards that share the K/V of one sequence (kv_host_keep's `world`): --split layer on cards that are not small.
inline int kv_world(bool split, bool small_card, size_t ranks) { return split && !small_card ? int(ranks) : 1; }
// Device rows of one K/V buffer under this plan (`world` cards share a sequence's K/V): shared by buffer allocation
// (kv_alloc_buffer_rows) and prefill planning (context_bytes, chunk retune, indexer credit, and kv_make_room).
inline size_t kv_plan_buffer_rows(size_t kv_keep, int world, int chunk = kPrefillChunkMax) {
    return kv_device_rows(kv_host_keep(kv_keep, world), std::max(chunk, 16384));
}
inline size_t kv_alloc_buffer_rows(size_t cap, size_t kv_keep, int world, size_t kv_plan_rows = 0) {
    return std::min(cap, std::max(kv_plan_buffer_rows(kv_keep, world, kPrefillChunkMax), kv_plan_rows));
}
// Whether old pages may go to host memory between two chunks: past the same length as after the prompt (kv_host_moves, `world`
// cards keep `world` times the rows), and only when the next chunk ends past the rows the device holds.
inline bool kv_chunk_moves(size_t written_rows, size_t rows_end, size_t device_rows, size_t keep, int world) {
    return rows_end > device_rows && kv_host_moves(written_rows, keep, world);
}
// The leading pages of one buffer that go to host memory so that the rows up to `rows_end` (the end of the next chunk) fit
// `device_rows` rows on the device: only what that chunk needs, counted in pages, so what a page has left over is the
// reserve and a short piece after a move moves nothing. Never a page that is not full yet: the next rows go into it.
// Each page moves once, however many chunks follow, and until then attention reads it at device speed: a plan 168 rows
// short moved 82K of 98K rows before, and the chunk after it took 25.6 s instead of 5.4 s (#538, RTX 5080 16 GB).
inline size_t kv_chunk_host_pages(size_t written_rows, size_t rows_end, size_t device_rows, size_t row_bytes, size_t page) {
    if (!page || !row_bytes) return 0;
    const auto pages = [&](size_t rows) { return (rows * row_bytes + page - 1) / page; };
    const size_t end = pages(std::max(written_rows, rows_end)), dev = pages(device_rows);
    return std::min(written_rows * row_bytes / page, end > dev ? end - dev : 0);
}
// What one buffer (`on_host`: 1 a page) gives back so that it holds `device_rows` rows on the device while the next chunk runs:
// `front` leading pages (kv_chunk_host_pages), and `tail` device pages past `rows_end`, which nobody has written yet. A resumed
// turn has both host pages and such a tail: the plan's share is mapped from the written rows on (KvBuf::set_share), so with the
// oldest pages on the host already it ends as many pages past the request, and moving written pages alone freed nothing.
struct KvRoomPages { size_t front = 0, tail = 0; };
inline KvRoomPages kv_chunk_room_pages(const std::vector<uint8_t> & on_host, size_t written_rows, size_t rows_end, size_t device_rows,
                                       size_t row_bytes, size_t page) {
    if (!page || !row_bytes) return {};
    KvRoomPages out;
    out.front = std::min(on_host.size(), kv_chunk_host_pages(written_rows, rows_end, device_rows, row_bytes, page));
    const auto pages = [&](size_t rows) { return std::min(on_host.size(), (rows * row_bytes + page - 1) / page); };
    const auto held = [&](size_t from) { return size_t(std::count(on_host.begin() + std::ptrdiff_t(from), on_host.end(), uint8_t(0))); };
    const size_t have = held(out.front), dev = pages(device_rows);
    out.tail = std::min(held(std::max(out.front, pages(std::max(written_rows, rows_end)))), have > dev ? have - dev : 0);
    return out;
}
// After the prompt every layer in `layers` asks for its K/V read buffer (`make`), once all of them have given their old pages
// back. `refused`: a layer's mark that it did not fit (UINT64_MAX: none), and `make` skips a marked layer. When pages moved
// between two chunks (kv_chunk_host_pages) the marks go first: those buffers were refused while the chunks held the memory.
// Else a refusal stands: asking again took 290 MB from the bank refill, and the reply after it ran out of memory (two slots,
// 16 GB, 45K prompt).
// Per-layer refusal record for host K/V gather creation (#538): remember the bank_epoch and the smallest init_rows that
// did not fit in that epoch so a refused 64-query prefill gather does not block a smaller 16-query decode gather.
struct HostGatherOom {
    uint64_t epoch = UINT64_MAX;
    int rows = INT_MAX;
    bool skips(uint64_t bank_epoch, int init_rows) const noexcept {
        return epoch == bank_epoch && init_rows >= rows;
    }
    void record(uint64_t bank_epoch, int init_rows) noexcept {
        if (epoch != bank_epoch || init_rows < rows) {
            epoch = bank_epoch;
            rows = init_rows;
        }
    }
    void clear() noexcept {
        epoch = UINT64_MAX;
        rows = INT_MAX;
    }
};
template <class Make>
inline void kv_gathers_after_prompt(std::vector<uint64_t> & refused, bool moved_mid_prompt, const std::vector<size_t> & layers, Make make) {
    if (moved_mid_prompt) std::fill(refused.begin(), refused.end(), UINT64_MAX);
    for (size_t l : layers) make(l);
}
template <class Make>
inline void kv_gathers_after_prompt(std::vector<HostGatherOom> & refused, bool moved_mid_prompt, const std::vector<size_t> & layers, Make make) {
    if (moved_mid_prompt) for (auto & r : refused) r.clear();
    for (size_t l : layers) make(l);
}
// Where the next page of an attention K/V buffer goes (#241): on the device while the buffer's device pages stay within
// the share the memory plan gave it (the decode tail its keep was sized for), else pinned host memory. No free-memory
// floor: the plan already kept the share free beside the banks, and a page the device cannot map falls back to the host
// one page at a time. A fixed 1 GB floor put every K/V page in host memory on a 16 GB card (about 600 MB free after
// the banks; decode 248 -> 35 tok/s), and a smaller share now moves pages one by one, never the whole buffer.
inline bool kv_page_on_device(size_t device_bytes, size_t page, size_t share) {
    return page <= share && device_bytes <= share - page;
}
// The end of the K/V rows one decode call writes (rows [pos, end)): what must be on the device before it runs, eager or a
// captured graph's replay (the caller maps each step's rows before it runs). #241 round 3: K/V pages are mapped when
// first written, not up front; the graph paths asked for every row up to the position bucket, which would map up to
// 32768 rows (738 MB on Qwen4-35B-A3B) at a sequence's first sparse step - more than a 16 GB card has free beside its
// banks (~690 MB).
inline int kv_step_rows_end(int pos, int n, int capacity) { return std::min(capacity, pos + n); }
// The end of the rows one request may write: its prompt, its reply budget and one verify block past the last token
inline int request_rows_end(int prompt, uint32_t reply, int drafts, int capacity) {
    const int64_t end = int64_t(prompt) + int64_t(reply) + int64_t(std::max(drafts, 0)) + 1;
    return int(std::min<int64_t>(capacity, end));
}
// The bytes of a K/V buffer's written rows in host memory (what kv_to_device brings back before a long prefill): host
// pages below the written end. Since #241 round 3 every unwritten page starts on the host; counting those as rows to move
// back put the whole unwritten capacity (up to the slot context) in the prefill plan's need.
inline size_t kv_written_host_bytes(const std::vector<uint8_t> & on_host, size_t page, size_t bytes, size_t cap_rows, size_t written_rows) {
    if (!page || !cap_rows) return 0;
    const size_t w = std::min(on_host.size(), (written_rows * (bytes / cap_rows) + page - 1) / page);
    size_t n = 0;
    for (size_t i = 0; i < w; ++i) if (on_host[i]) n += page;
    return n;
}
// Invariant of a K/V buffer's pages (#241 review): among the written pages, the host ones form a prefix (kv_to_host moves
// the oldest; host_rows() counts the leading host pages and QsaGather caches only rows below it). A host page after a
// device page is read in place over PCIe, uncached, and keeps the decode step off its CUDA graph.
inline bool kv_host_is_prefix(const std::vector<uint8_t> & on_host, size_t written_pages) {
    const size_t w = std::min(written_pages, on_host.size());
    size_t i = 0;
    while (i < w && on_host[i]) ++i;
    for (; i < w; ++i) if (on_host[i]) return false;
    return true;
}
// Whether written rows sit on the host. Pages past the written ones are host pages until a write promotes them, so counting
// them says yes for every buffer that is not full: each request then dropped its kept sequence and its graphs (#441).
inline bool kv_host_holds_rows(const std::vector<uint8_t> & on_host, size_t written_pages) {
    const size_t w = std::min(written_pages, on_host.size());
    return std::any_of(on_host.begin(), on_host.begin() + ptrdiff_t(w), [](uint8_t h) { return h != 0; });
}
// Leading pages a fresh buffer puts on the host before `written` bytes are copied in at once (conversation state import):
// kv_to_host's front for that length (`front`), and at least the written pages the device share cannot hold, so the share
// takes the newest rows and the host pages stay a prefix of the written ones.
inline size_t kv_fill_host_pages(size_t written, size_t page, size_t share, size_t front) {
    if (!page) return 0;
    const size_t w = (written + page - 1) / page, s = share / page;
    return std::min(w, std::max(front, w > s ? w - s : 0));
}
// --prompt-cache, one request's start once its reused prefix `reused` is final: which of the slot's kept states it can no
// longer read, so they go before the plan reads the free memory. The snapshot (recurrent / conv / PLE state at snap_) is
// read only by a restore (reused > 0); the grid and block states only while the K/V below them is kept. The plan's room
// was measured at start with none of them on the device, so one left in place is device memory the plan neither counts
// nor releases.
struct KeptStateDrops { bool snapshot = false, grid = false, block = false; };
inline KeptStateDrops kept_states_unread(int reused, int grid_snap, int block_snap) {
    KeptStateDrops d;
    d.snapshot = reused <= 0;  // a new conversation (its last one is in the park, on the host, when there is one)
    d.grid = reused <= 0 || reused < grid_snap;
    d.block = reused <= 0 || reused < block_snap;
    return d;
}
// One sequence, a request's start: whether what the last request's decode grew (FP8 activation rows, the pool's cached
// blocks) goes before this request's plan reads the free memory - for a resumed conversation (reused > 0) too, which
// before #241 round 3 kept them (only a new conversation's bank regrow released them). A resumed one keeps its host K/V
// gathers: its prefill reads the kept rows through them, and the plan's make_room releases them only when it is short.
// Several sequences keep everything: another slot's decode reads it.
inline bool start_releases_decode_buffers(int reused, size_t sequences) { return (void)reused, sequences == 1; }
// Tri-state TQFN_PREFILL_MXFP8 override (-1: auto/plan decides, 0: off, 1: force on).
inline int fp8_prefill_env_override(const char * env) noexcept {
    const bool t = tqllm::parse_env_bool(env, true);
    const bool f = tqllm::parse_env_bool(env, false);
    if (t == f) return t ? 1 : 0;
    const long long v = tqllm::parse_env_int(env, -1);
    return v >= 0 ? (v != 0 ? 1 : 0) : -1;
}
// TQFN_ARENA_MB override in MiB (<= 0, empty, or invalid returns 0 so the default rule stands).
inline int parse_arena_mb_override(const char * env) noexcept {
    constexpr long long kMaxArenaMb = 1048576;
    return int(tqllm::parse_env_int(env, 0, 0, kMaxArenaMb));
}
// TQFN_MTP_SLOTS override clamped to [1, max(1, experts)] with fallback when empty/invalid.
inline int parse_mtp_slots(const char * env, int default_slots, int experts) noexcept {
    return int(tqllm::parse_env_int(env, default_slots, 1, std::max(1, experts)));
}
// TQFN_VERIFY_HEAD override (0/off/false/no disables; u4h selects U4h; k3 or default selects K3).
enum class VerifyHeadMode { Off, K3, U4h };
inline VerifyHeadMode parse_verify_head_mode(const char * env) noexcept {
    if (!tqllm::parse_env_bool(env, true)) return VerifyHeadMode::Off;
    if (env) {
        const char * b = nullptr;
        const char * e = nullptr;
        tqllm::env_flags_detail::trim_ascii(env, b, e);
        if (tqllm::env_flags_detail::eq_ascii_ci(b, e, "u4h")) return VerifyHeadMode::U4h;
    }
    return VerifyHeadMode::K3;
}
// Pure host mirror of Fp8Gemm::mxfp8_scale_bytes(rows, k).
inline size_t fp8_mxfp8_scale_bytes(int rows, int k) noexcept {
    if (rows <= 0 || k <= 0) return 0;
    const size_t r_pad = tqllm::prefill_mul_sat((size_t(rows) + 127) / 128, size_t(128));
    const size_t kb_pad = tqllm::prefill_mul_sat((size_t(k) / 32 + 3) / 4, size_t(4));
    return tqllm::prefill_mul_sat(r_pad, kb_pad);
}
// Persistent MXFP8 weight cache budget when ample unborrowed headroom remains beyond the prefill plan.
inline size_t fp8_resident_weight_budget(size_t headroom_bytes) noexcept {
    const size_t gib = 4 * bank_tier_keep_bytes(false, true);
    return headroom_bytes >= 12 * gib ? std::min(4 * gib, (headroom_bytes - 8 * gib) / 2) : 0;
}
// Immediate device bytes allocated by Fp8Gemm::init(max_w, init_x, max_rows, max_tok, ..., ws_bytes).
inline size_t fp8_gemm_init_bytes(size_t max_w, size_t init_x, int max_rows, int max_tok, size_t ws_bytes) noexcept {
    const size_t sw_sx = (size_t(std::max(0, max_rows)) + size_t(std::max(0, max_tok))) * 4;
    const size_t mx_sw = max_w / 32 + size_t(std::max(0, max_rows)) * 4 + 262144;
    const size_t mx_sx = init_x / 32 + size_t(std::max(0, max_tok)) * 4 + 262144;
    size_t total = tqllm::prefill_add_sat(max_w, init_x);
    total = tqllm::prefill_add_sat(total, sw_sx);
    total = tqllm::prefill_add_sat(total, mx_sw);
    total = tqllm::prefill_add_sat(total, mx_sx);
    return tqllm::prefill_add_sat(total, ws_bytes);
}
// Peak device bytes held during prefill by Fp8Gemm (including x8/mx_sx growth for trunk tokens and inline MTP eh_proj) + fp8_tmp_.
inline size_t fp8_gemm_peak_bytes(size_t max_w, size_t init_x, int max_rows, int max_tok,
                                  int peak_tokens, int hidden, size_t ws_bytes,
                                  size_t tmp_w_elems, int max_x_cols = 0,
                                  int mtp_eh_rows = 0, int mtp_eh_cols = 0) noexcept {
    const int x_cols = std::max(std::max(0, hidden), max_x_cols);
    const size_t trunk_x = tqllm::prefill_mul_sat(size_t(std::max(0, peak_tokens)), size_t(x_cols));
    const size_t eh_x = tqllm::prefill_mul_sat(size_t(std::max(0, mtp_eh_rows)), size_t(std::max(0, mtp_eh_cols)));
    const size_t peak_x = std::max({init_x, trunk_x, eh_x});
    const size_t sw_sx = (size_t(std::max(0, max_rows)) + size_t(std::max(0, max_tok))) * 4;
    const size_t mx_sw = std::max(max_w / 32 + size_t(std::max(0, max_rows)) * 4 + 262144,
                                  fp8_mxfp8_scale_bytes(max_rows, std::max(32, x_cols)));
    const size_t eh_sx = (mtp_eh_rows > 0 && mtp_eh_cols > 0)
        ? fp8_mxfp8_scale_bytes(mtp_eh_rows, std::max(32, mtp_eh_cols)) : 0;
    const size_t mx_sx = std::max({peak_x / 32 + size_t(std::max(0, max_tok)) * 4 + 262144,
                                   fp8_mxfp8_scale_bytes(peak_tokens, std::max(32, x_cols)),
                                   eh_sx});
    const size_t tmp = tqllm::prefill_mul_sat(tmp_w_elems, size_t(2));
    size_t total = tqllm::prefill_add_sat(max_w, peak_x);
    total = tqllm::prefill_add_sat(total, sw_sx);
    total = tqllm::prefill_add_sat(total, mx_sw);
    total = tqllm::prefill_add_sat(total, mx_sx);
    total = tqllm::prefill_add_sat(total, ws_bytes);
    return tqllm::prefill_add_sat(total, tmp);
}
enum class Fp8PrefillMode : uint8_t { Off = 0, Compact = 1, Full = 2 };
struct Fp8PrefillConfig {
    bool supported = false;
    bool exact = false;         // --exact on or strict: MXFP8 is a lossy mode, only with --exact off (#517)
    bool blocked = false;       // dense_int8 / f32_q6 / exact_f32 / cpu_q8_projection
    int env_override = -1;      // -1: auto (plan decides), 0: off, 1: force on
    int tokens = 0;             // max tokens in a chunk / step
    int dense_min = 256;
    int sub = 2048;
    int hidden = 0;
    int max_x_cols = 0;         // widest dense quantized input width (e.g. ssm_out / attn_output / output_hc_down)
    size_t max_w_elems = 0;     // largest dense quantized matrix (rows * cols)
    size_t fp8_now = 0;         // retained prefill fp8_ scratch capacity (+ fp8_tmp_ when fp8_ active), excluding res_used_
    size_t fp8_res_now = 0;     // currently retained fp8_->resident_used() bytes
    int hc = 0;                 // > 0 when inline MTP eh_proj runs m * hc rows
    int mtp_eh_cols = 0;        // eh_proj input width (2 * hidden, or hidden when split)
    size_t ws_full = tqllm::prefill_arena_bytes(0) / 2;
    size_t ws_compact = tqllm::prefill_arena_bytes(0) / 4;
};
struct Fp8PrefillPlan {
    Fp8PrefillMode mode = Fp8PrefillMode::Off;
    size_t max_w = 0;
    size_t init_x = 0;
    int max_rows = 16384;
    int max_tok = 8192;
    size_t ws_bytes = 0;
    size_t res_budget = 0;
    size_t init_bytes = 0;      // immediate allocations in Fp8Gemm::init
    size_t peak_bytes = 0;      // peak fp8_ scratch + fp8_tmp_ bytes during prefill
    size_t add_bytes = 0;       // additional bytes beyond fp8_now
};
inline bool fp8_prefill_eligible(const Fp8PrefillConfig & cfg) noexcept {
    return cfg.supported && !cfg.exact && !cfg.blocked && cfg.env_override != 0 &&
           cfg.dense_min > 0 && cfg.tokens >= cfg.dense_min;
}
inline Fp8PrefillPlan size_fp8_prefill_mode(const Fp8PrefillConfig & cfg, Fp8PrefillMode mode, size_t headroom_bytes = 0) noexcept {
    if (!fp8_prefill_eligible(cfg) || mode == Fp8PrefillMode::Off) return {};
    const size_t h = size_t(std::max(1, cfg.hidden > 0 ? cfg.hidden : 2048));
    const int x_cols = std::max(cfg.hidden > 0 ? cfg.hidden : 2048, cfg.max_x_cols);
    const size_t w_base = cfg.max_w_elems > 0 ? cfg.max_w_elems : h * h * 4;
    Fp8PrefillPlan p;
    p.mode = mode;
    const size_t ws = mode == Fp8PrefillMode::Full
        ? (cfg.ws_full ? cfg.ws_full : tqllm::prefill_arena_bytes(0) / 2)
        : (cfg.ws_compact ? cfg.ws_compact : tqllm::prefill_arena_bytes(0) / 4);
    p.ws_bytes = ws;
    if (mode == Fp8PrefillMode::Full) {
        p.max_w = std::max(ws / 2, w_base);
        p.init_x = ws / 2;
        p.res_budget = fp8_resident_weight_budget(headroom_bytes);
    } else {
        p.max_w = std::max(ws / 4, w_base);
        const size_t sub_x = tqllm::prefill_mul_sat(size_t(std::max(1, cfg.sub > 0 ? cfg.sub : 2048)), size_t(x_cols));
        p.init_x = std::clamp(sub_x, ws / 8, ws / 2);
    }
    const int eh_m = (cfg.hc > 0 && cfg.mtp_eh_cols > 0) ? std::min(2048, std::max(0, cfg.tokens)) : 0;
    const int eh_rows = eh_m * std::max(0, cfg.hc);
    p.init_bytes = fp8_gemm_init_bytes(p.max_w, p.init_x, p.max_rows, p.max_tok, p.ws_bytes);
    p.peak_bytes = fp8_gemm_peak_bytes(p.max_w, p.init_x, p.max_rows, p.max_tok, cfg.tokens, cfg.hidden,
                                       p.ws_bytes, w_base, x_cols, eh_rows, cfg.mtp_eh_cols);
    p.add_bytes = p.peak_bytes > cfg.fp8_now ? p.peak_bytes - cfg.fp8_now : 0;
    return p;
}
// Computed-memory-plan sizing and admission for MXFP8 prefill buffers (#260): replaces the fixed card-size cutoff.
// Admits Full when headroom fits it, Compact (smaller workspace/scratch) when headroom is tight, or Off when short.
inline Fp8PrefillPlan select_fp8_prefill_plan(const Fp8PrefillConfig & cfg, size_t headroom_bytes) noexcept {
    if (!fp8_prefill_eligible(cfg)) return {};
    const Fp8PrefillPlan full = size_fp8_prefill_mode(cfg, Fp8PrefillMode::Full, headroom_bytes);
    if (headroom_bytes >= full.add_bytes) return full;
    const Fp8PrefillPlan compact = size_fp8_prefill_mode(cfg, Fp8PrefillMode::Compact, headroom_bytes);
    if (headroom_bytes >= compact.add_bytes) return compact;
    return cfg.env_override == 1 ? compact : Fp8PrefillPlan{};
}
// Size MXFP8 buffers together with chunk/block choice (#260): when multi-chunk headroom at the largest plain chunk
// is too tight for MXFP8, allow stepping down up to 1/4 chunk (e.g. 28672 -> 24576) if Full/Compact MXFP8 then fits,
// while never splitting a 1-chunk prompt or shrinking an explicit --prefill-chunk. Uses fp8_now=0 for schedule determinism.
inline tqllm::PrefillChoice prefill_choice_with_fp8(
    const tqllm::PrefillShape & s, const tqllm::PrefillTuningFn & tune_for, const Fp8PrefillConfig & fp8_cfg,
    int prompt_tokens, size_t room, size_t mtp_bytes, size_t heads, int chunk0, int block0, int min_chunk,
    bool chunk_set = false, bool step_first = false, int step_block_max = 512) {
    const auto plain = tqllm::prefill_choice(s, tune_for, prompt_tokens, room, mtp_bytes, heads, chunk0, block0, min_chunk, step_first, step_block_max);
    Fp8PrefillConfig cfg0 = fp8_cfg; cfg0.fp8_now = 0; cfg0.fp8_res_now = 0; cfg0.tokens = prompt_tokens;
    if (!plain.need || !fp8_prefill_eligible(cfg0) || plain.chunk < min_chunk) return plain;
    const int min_fp8 = (chunk_set || prompt_tokens <= plain.chunk) ? plain.chunk : std::max(min_chunk, plain.chunk * 3 / 4);
    for (const Fp8PrefillMode mode : {Fp8PrefillMode::Full, Fp8PrefillMode::Compact}) {
        const auto tune_fp8 = [&](int ch, int bl) {
            tqllm::PrefillTuning tn = tune_for(ch, bl);
            Fp8PrefillConfig mc = cfg0; mc.tokens = std::min(prompt_tokens, ch); mc.sub = std::min(mc.sub, bl);
            tn.fp8_gemm_bytes = size_fp8_prefill_mode(mc, mode, 0).peak_bytes;
            return tn;
        };
        const auto fc = tqllm::prefill_choice(s, tune_fp8, prompt_tokens, room, mtp_bytes, heads, plain.chunk, block0, min_fp8, step_first, step_block_max);
        if (fc.need) return fc;
    }
    return plain;
}
// Headroom kept free when ensure_fp8 / ensure_head_fp8 allocates outside a prefill plan (batched decode, unplanned step).
inline size_t fp8_unplanned_keep_bytes(bool reserve_set, long reserve_mb, bool mma_m16n8 = true) noexcept {
    return std::max(bank_tier_keep_bytes(true, false), select_prefill_reserve_bytes(reserve_set, reserve_mb, true, mma_m16n8));
}
// Whether LM-head MXFP8 (output.weight) + its init buffers + FP16 dequant temporary + head logits chunk fit beside `keep_bytes`.
inline bool head_fp8_fits(bool exact, size_t free_bytes, int rows, int k,
                          size_t ws_bytes, size_t keep_bytes, int max_count = 256) noexcept {
    if (exact || rows <= 0 || k <= 0) return false;
    const size_t w8 = tqllm::prefill_mul_sat(size_t(rows), size_t(k));
    const size_t init_w = std::min(w8, ws_bytes / 4);
    const size_t init_x = tqllm::prefill_mul_sat(size_t(k), size_t(256));
    const size_t init_b = fp8_gemm_init_bytes(init_w, init_x, rows, 256, ws_bytes);
    const size_t scales = fp8_mxfp8_scale_bytes(rows, k);
    const size_t tmp = tqllm::prefill_mul_sat(w8, size_t(2));
    const size_t logits_chunk = tqllm::prefill_mul_sat(size_t(std::clamp(max_count, 1, 256)),
                                                       tqllm::prefill_mul_sat(size_t(rows), sizeof(float)));
    size_t need = tqllm::prefill_add_sat(init_b, w8);
    need = tqllm::prefill_add_sat(need, scales);
    need = tqllm::prefill_add_sat(need, tmp);
    need = tqllm::prefill_add_sat(need, logits_chunk);
    return free_bytes >= need && free_bytes - need >= keep_bytes;
}
// Additional device bytes needed to run head MXFP8 on an already-initialized head_fp8_ instance.
inline bool head_fp8_reuse_fits(bool exact, size_t free_bytes, int rows, int k, int max_count,
                                size_t keep_bytes, bool is_cached, size_t cur_tmp_bytes, size_t cur_w8_cap,
                                size_t cur_mx_sw_cap, size_t cur_x8_cap, size_t cur_mx_sx_cap,
                                size_t res_budget_rem, size_t cur_logits_bytes, bool alloc_logits = true) noexcept {
    if (exact || rows <= 0 || k <= 0) return false;
    const size_t w8 = tqllm::prefill_mul_sat(size_t(rows), size_t(k));
    const size_t scales = fp8_mxfp8_scale_bytes(rows, k);
    const size_t tmp = tqllm::prefill_mul_sat(w8, size_t(2));
    const int c = std::clamp(max_count, 1, 256);
    const size_t x_need = tqllm::prefill_mul_sat(size_t(c), size_t(k));
    const size_t sx_need = fp8_mxfp8_scale_bytes(c, k);
    const size_t logits_need = alloc_logits
        ? tqllm::prefill_mul_sat(size_t(c), tqllm::prefill_mul_sat(size_t(rows), sizeof(float))) : 0;
    size_t need = 0;
    if (!is_cached) {
        need = tqllm::prefill_add_sat(need, tmp > cur_tmp_bytes ? tmp - cur_tmp_bytes : 0);
        const size_t w_add = (tqllm::prefill_add_sat(w8, scales) <= res_budget_rem)
            ? tqllm::prefill_add_sat(w8, scales)
            : tqllm::prefill_add_sat(w8 > cur_w8_cap ? w8 - cur_w8_cap : 0,
                                     scales > cur_mx_sw_cap ? scales - cur_mx_sw_cap : 0);
        need = tqllm::prefill_add_sat(need, w_add);
    }
    need = tqllm::prefill_add_sat(need, x_need > cur_x8_cap ? x_need - cur_x8_cap : 0);
    need = tqllm::prefill_add_sat(need, sx_need > cur_mx_sx_cap ? sx_need - cur_mx_sx_cap : 0);
    need = tqllm::prefill_add_sat(need, logits_need > cur_logits_bytes ? logits_need - cur_logits_bytes : 0);
    return free_bytes >= need && free_bytes - need >= keep_bytes;
}
// Release transient prefill FP8 buffers in release_prefill() so bank refills and subsequent requests keep full room;
// retain persistent cached weights only when keep_buffers is active or free VRAM stays above keep_bytes.
inline bool should_release_fp8_prefill(bool keep_buffers, size_t resident_used, size_t free_bytes, size_t keep_bytes) noexcept {
    if (keep_buffers) return false;
    if (resident_used == 0) return true;
    return free_bytes < keep_bytes;
}
// Retain cached head_fp8_ across prefills while keep_buffers is active or free VRAM stays at or above keep_bytes;
// release_fp8_all() still drops head_fp8_ for ops.make_room, park_heads, and low-VRAM cleanup.
inline bool should_release_head_fp8(bool keep_buffers, size_t free_bytes, size_t keep_bytes) noexcept {
    return !keep_buffers && free_bytes < keep_bytes;
}
// Pre-borrow FP8 preparation: never shrink Full -> Compact scratch before borrow_banks() (admit_fp8_prefill already
// credited retained scratch via fp8_now); only release prefill FP8 on Off or evict excess res_ (uncredited in fp8_now).
enum class Fp8PreBorrowAction : uint8_t { None = 0, ReleasePrefill = 1, EvictResOnly = 2 };
inline Fp8PreBorrowAction fp8_pre_borrow_action(Fp8PrefillMode mode, bool has_fp8, bool has_fp8_tmp,
                                                bool keep_buffers, size_t res_used, size_t res_budget) noexcept {
    if (mode == Fp8PrefillMode::Off)
        return (!keep_buffers && (has_fp8 || has_fp8_tmp)) ? Fp8PreBorrowAction::ReleasePrefill : Fp8PreBorrowAction::None;
    return (has_fp8 && res_used > res_budget) ? Fp8PreBorrowAction::EvictResOnly : Fp8PreBorrowAction::None;
}
// Additional prefill need after shrinking retained fp8_ scratch (Full -> Compact) from fp8_now_before to fp8_now_after,
// restoring the portion of the freed scratch that admit_fp8_prefill() had credited against peak_bytes.
inline size_t fp8_shrink_need_delta(size_t peak_bytes, size_t fp8_now_before, size_t fp8_now_after) noexcept {
    const size_t add_before = peak_bytes > fp8_now_before ? peak_bytes - fp8_now_before : 0;
    const size_t add_after = peak_bytes > fp8_now_after ? peak_bytes - fp8_now_after : 0;
    return add_after > add_before ? add_after - add_before : 0;
}
struct Fp8AdmitInput {
    bool picked_no_borrow = false;
    bool stay_resident = false;
    bool borrow_all = false;
    bool borrow_count_mode = false;
    int borrow_count = 0;
    bool small_card = false;
    bool all_res = false;
    size_t free_now = 0;
    size_t mtp_live = 0;
    size_t banks_total = 0;
    size_t no_borrow_headroom = 0;
    size_t staging_if_borrow = 0;
    bool kv_inline_single_chunk = false;
    std::vector<size_t> bank_bytes_lru;
    Fp8PrefillConfig cfg{};
};
inline Fp8PrefillPlan admit_fp8_prefill(const Fp8AdmitInput & in, tqllm::PrefillPlan & plan,
                                        tqllm::PrefillPlan & ledger_plan, size_t * out_headroom = nullptr) {
    const size_t free_with_mtp = tqllm::prefill_add_sat(in.free_now, in.mtp_live);
    size_t avail = free_with_mtp;
    if (in.picked_no_borrow) {
        avail = free_with_mtp > in.no_borrow_headroom ? free_with_mtp - in.no_borrow_headroom : 0;
    } else if (!in.stay_resident) {
        size_t borrowable = in.banks_total;
        if (!in.borrow_all && in.borrow_count_mode) {
            const int k = std::clamp(in.borrow_count, 0, int(in.bank_bytes_lru.size()));
            borrowable = 0;
            for (int i = 0; i < k; ++i) borrowable = tqllm::prefill_add_sat(borrowable, in.bank_bytes_lru[size_t(i)]);
        }
        avail = tqllm::prefill_add_sat(free_with_mtp, borrowable);
    }
    const auto eval_add = [&](size_t add_bytes) {
        struct Eval { bool fits = false; size_t stg = 0, need_after = 0, rel_after = 0, spare_after = 0; };
        Eval ev;
        const size_t need_tmp = tqllm::prefill_add_sat(ledger_plan.need, add_bytes);
        const bool borrows = in.borrow_all || (in.borrow_count_mode && in.borrow_count > 0) || need_tmp > free_with_mtp;
        ev.stg = (borrows && in.staging_if_borrow > 0) ? in.staging_if_borrow : 0;
        ev.need_after = tqllm::prefill_add_sat(need_tmp, ev.stg);
        ev.rel_after = ev.need_after > free_with_mtp ? ev.need_after - free_with_mtp : 0;
        tqllm::PrefillPlan tmp_p; tmp_p.release = ev.rel_after;
        ev.spare_after = tqllm::borrow_spare_bytes(tmp_p, in.small_card && !in.all_res);
        ev.fits = tqllm::prefill_add_sat(ev.need_after, ev.spare_after) <= avail;
        return ev;
    };
    if (out_headroom) {
        const size_t base_spare = tqllm::borrow_spare_bytes(ledger_plan, in.small_card && !in.all_res);
        const size_t base_req = tqllm::prefill_add_sat(ledger_plan.need, base_spare);
        *out_headroom = avail > base_req ? avail - base_req : 0;
    }
    Fp8PrefillPlan fp8;
    if (fp8_prefill_eligible(in.cfg)) {
        const Fp8PrefillPlan full = size_fp8_prefill_mode(in.cfg, Fp8PrefillMode::Full, 0);
        const Fp8PrefillPlan compact = size_fp8_prefill_mode(in.cfg, Fp8PrefillMode::Compact, 0);
        if (eval_add(full.add_bytes).fits) fp8 = full;
        else if (eval_add(compact.add_bytes).fits || in.cfg.env_override == 1) fp8 = compact;
    }
    const auto fin = eval_add(fp8.add_bytes);
    if (fp8.add_bytes > 0) {
        tqllm::apply_fp8_gemm_plan(plan, fp8.add_bytes, free_with_mtp);
        ledger_plan.need = tqllm::prefill_add_sat(ledger_plan.need, fp8.add_bytes);
    }
    if (fin.stg > 0) {
        tqllm::apply_staging_restore(plan, fin.stg, free_with_mtp, in.kv_inline_single_chunk);
        ledger_plan.need = tqllm::prefill_add_sat(ledger_plan.need, fin.stg);
    }
    ledger_plan.release = ledger_plan.need > free_with_mtp ? ledger_plan.need - free_with_mtp : 0;
    if (fp8.mode == Fp8PrefillMode::Full) {
        const bool borrows_any = ledger_plan.release > 0 || in.borrow_all || (in.borrow_count_mode && in.borrow_count > 0);
        if (!borrows_any) {
            const size_t unb_base = in.picked_no_borrow
                ? (free_with_mtp > in.no_borrow_headroom ? free_with_mtp - in.no_borrow_headroom : 0)
                : free_with_mtp;
            const size_t unb_with_res = tqllm::prefill_add_sat(unb_base, in.cfg.fp8_res_now);
            const size_t unb_headroom = unb_with_res > ledger_plan.need ? unb_with_res - ledger_plan.need : 0;
            fp8.res_budget = fp8_resident_weight_budget(unb_headroom);
        } else {
            fp8.res_budget = 0;
        }
    }
    return fp8;
}
struct Fp8MtpClearResult { bool mtp_will_clear = false; size_t mtp_live = 0; };
inline bool fp8_mtp_clears_before_admit(bool multi_chunk, bool borrow_all, bool clear_mtp_for_resident,
                                        size_t plan_release, bool has_mtp_cache) noexcept {
    return has_mtp_cache && multi_chunk && (borrow_all || clear_mtp_for_resident || plan_release > 0);
}
inline Fp8MtpClearResult fp8_settle_mtp_clear(bool multi_chunk, bool borrow_all, bool clear_mtp_for_resident,
                                              bool has_mtp_cache, size_t mtp_live_all, size_t free_now,
                                              tqllm::PrefillPlan & plan, tqllm::PrefillPlan & ledger_plan) noexcept {
    const bool will_clear = fp8_mtp_clears_before_admit(
        multi_chunk, borrow_all, clear_mtp_for_resident, std::max(plan.release, ledger_plan.release), has_mtp_cache);
    if (will_clear && mtp_live_all > 0) {
        const size_t free_after_mtp = tqllm::prefill_add_sat(free_now, mtp_live_all);
        plan.release = plan.need > free_after_mtp ? plan.need - free_after_mtp : 0;
        ledger_plan.release = ledger_plan.need > free_after_mtp ? ledger_plan.need - free_after_mtp : 0;
    }
    return {will_clear, will_clear ? mtp_live_all : 0};
}
// The part of a prefill plan's need already allocated by the sequence: its K/V pages on the device and the indexer keys
// of its attention layers (the plan counts both per layer; #241 round 3: a resumed 60.9K turn on a 16 GB card was
// refused with ~150-200 MB of its own indexer keys counted as still needed), never more than the plan's context term.
inline size_t plan_resident_bytes(size_t kv_device, size_t indexer_keys, size_t need, size_t peak) {
    return std::min(resident_kv_in_plan(kv_device + indexer_keys, need, peak), need);
}
// Resident credit for the borrow ledger: sized plans already exclude allocated K/V and indexer layers in check_att,
// so only general plans (which count full attn context_bytes) subtract resident K/V + indexer bytes (#267).
inline size_t ledger_resident_credit(bool sized_context, size_t kv_device, size_t indexer_keys, size_t need, size_t peak) {
    return sized_context ? 0 : plan_resident_bytes(kv_device, indexer_keys, need, peak);
}
// Host VMM K/V bytes this prefill must bring/promote to device: written host pages (when move_kv_back) plus unwritten
// host pages in [written_rows, prompt_end) that ensure_range_on_device() will map, capped by remaining device_share (#267).
inline size_t kv_prefill_host_promote_bytes(const std::vector<uint8_t> & on_host, size_t page, size_t bytes,
                                            size_t cap_rows, size_t written_rows, size_t prompt_end,
                                            size_t device_bytes, size_t share_bytes, bool move_kv_back) {
    if (!page || !cap_rows) return 0;
    const size_t row_bytes = bytes / cap_rows;
    if (!row_bytes) return 0;
    const size_t end_rows = std::min(cap_rows, std::max(written_rows, prompt_end));
    const size_t p_end = std::min(on_host.size(), (end_rows * row_bytes + page - 1) / page);
    const size_t p_start = move_kv_back ? 0 : std::min(p_end, (written_rows * row_bytes) / page);
    size_t host_need = 0;
    for (size_t i = p_start; i < p_end; ++i) if (on_host[i]) host_need += page;
    if (share_bytes == SIZE_MAX) return host_need;
    const size_t room = share_bytes > device_bytes ? (share_bytes - device_bytes) : 0;
    return std::min(host_need, room);
}
// What one buffer adds on the device in a prompt that brings its old rows back: kv_to_device moves the written host pages
// whatever the share says; the prompt's own rows map only within the share, and past it a new page takes an old one's place.
struct KvBack {
    size_t written = 0;  // the written host pages
    size_t share = 0;    // written and new pages the share still has room for
    size_t fresh = 0;    // the new pages among them, if none of the written ones came back
    size_t all() const { return std::max(written, share); }
};
inline KvBack kv_back(const std::vector<uint8_t> & on_host, size_t page, size_t bytes, size_t cap_rows, size_t written_rows,
                      size_t prompt_end, size_t device_bytes, size_t share_bytes) {
    KvBack b;
    b.written = kv_written_host_bytes(on_host, page, bytes, cap_rows, written_rows);
    b.share = kv_prefill_host_promote_bytes(on_host, page, bytes, cap_rows, written_rows, prompt_end, device_bytes, share_bytes, true);
    const size_t open = kv_prefill_host_promote_bytes(on_host, page, bytes, cap_rows, written_rows, prompt_end, device_bytes, SIZE_MAX, true);
    b.fresh = std::min(open - std::min(open, b.written), share_bytes > device_bytes ? share_bytes - device_bytes : 0);
    return b;
}
// The written rows kv_to_device may bring back when the plan counted `counted` of `all`: all of them, or what is left beside
// the new pages of every buffer. The walk goes layer by layer, so without that the last layers' new pages would find no room.
inline size_t kv_back_written(size_t written, size_t counted, size_t all, size_t fresh) {
    return counted >= all ? written : std::min(written, counted - std::min(counted, fresh));
}
// The host K/V a prefill plan counts as coming back to the device: all of it when the free memory and every bank together
// hold it beside the rest of the plan's need, else what fits, and never less than `counted` (already in need).
inline size_t kv_back_counted(size_t counted, size_t all, size_t need, size_t free_with_banks) {
    return std::max(counted, std::min(all, counted + (free_with_banks > need ? free_with_banks - need : 0)));
}
// Free VRAM headroom kept for arena/prefill scratch while kv_to_device() pulls written host pages back: uses the
// planned trunk need minus those host KV bytes (floored at the plan's workspace reserve) instead of a fixed 3 GiB cutoff (#267).
inline size_t kv_to_device_keep_free(size_t trunk_need, size_t host_kv_back, size_t floor_bytes) {
    const size_t after_kv = trunk_need > host_kv_back ? trunk_need - host_kv_back : 0;
    return std::max(floor_bytes, after_kv);
}
// Rows of the shared QSA selection scratch for a step of `rows` queries. Decode takes 16. A chat turn's new rows
// (--turn-chunks fast, up to kTurnFastStep) take one size, so turns of 34 and then 36 rows do not free and build it again
// between layers (a device sync, a pool trim and six allocations); short of memory, the step's own rows.
inline size_t qsa_scratch_row_bytes(int capacity) {  // the lean scratch (QsaBatchScratch): query, score bits, sorted keys, positions
    return size_t(4 * 128) * 4 + std::max<size_t>(size_t(std::max(0, capacity)) / 4, 1024) * 4 + 1024 * 8 + size_t(2048 + 3) * 5;
}
inline int qsa_scratch_rows(int rows, int capacity, size_t free) {
    if (rows <= 16) return 16;
    if (rows > kTurnFastStep) return rows;
    return free >= bank_tier_keep_bytes(false, true) + size_t(kTurnFastStep) * qsa_scratch_row_bytes(capacity) ? kTurnFastStep : rows;
}
struct MemShape {
    int attention_layers = 0;  // layers with QSA indexer keys
    int kv_heads = 0, head_dim = 0, index_dim = 0;
    int experts = 0, topk = 0;
    size_t kv_pos_bytes = 0;   // 0: default bf16 + conservative indexer; >0: exact format K+V bytes/pos + ring indexer
};

struct MemRun {
    int context = 0;             // tokens per slot
    bool kv_host = false;        // K/V of positions older than kv_host_keep move to host memory in decode
    int kv_host_keep = -1;       // < 0: default (16384 on small cards, 32768 otherwise); >= 0: explicit override
    size_t sequences = 1;        // --np
    bool small_card = false;     // < 16 GiB free or <= 17000 MiB total with partial expert banks
    int pool_rows = 0;           // the decode CPU pool's row budget (0: no pool): decode_rules.hpp cpu_pool_rows
    bool caching = false;        // --prompt-cache: every slot keeps its full context
    int manifest_drafts = 3;
    bool dflash = false;         // DFlash2 drafter loaded: reserve lazy verify / head buffer room on small cards
    bool kv_unified = false;     // --kv-unified: slots share one context budget; reserve stays 256 MiB and keep_state uses measured state
    size_t pool_headroom = 0;    // extra CUDA driver pool / multi-slot graph headroom beyond warm-up free VRAM
    int qsa_from = 2048;         // --qsa-from: dense BF16 side-buffer threshold when trunk K/V is quantized
    bool mma_m16n8 = true;       // sm_80+ tensor-core MMA capability (false on sm_70 Volta, where kv_vmm_pages depends on keep)
};

struct ContextKeep { size_t state = 0, reserve = 0; };

inline int effective_kv_host_keep(const MemRun & r) {
    return r.kv_host_keep >= 0 ? r.kv_host_keep : default_kv_host_keep(r.small_card);
}

// The device memory a full context keeps beside the banks: its attention state (less the K/V that lives in host memory
// in decode) and the decode reserve. 2 GB reserve past 64K (the 245K cells at 64 / 72 slots failed with 1 GB; decode
// scratch, the MTP bank rebuilt after a multi-chunk prompt, prefill staging and refill staging). Up to 64K: 1 GB for one
// sequence (3090, 1.4.3 at --context 65536: 256 MB left 537 MB free after warm-up and 31 of 200 GSM8K decodes of up to
// 4096 tokens failed "out of memory" with ~90 MB free), 256 MB for several (their keep already holds a measured state per
// extra sequence; 11-03 np 2 chat decode kept 1.05-1.15 GB free; np 8 at 8K per slot keeps 145 slots / layer).
inline ContextKeep context_keep(const MemShape & s, const MemRun & r) {
    const size_t keep = size_t(std::max(0, effective_kv_host_keep(r)));
    const size_t kv_row = s.kv_pos_bytes ? s.kv_pos_bytes : size_t(2) * size_t(s.kv_heads) * size_t(s.head_dim) * 2;  // K + V per position
    const size_t twice_keep = tqllm::prefill_mul_sat(size_t(2), keep);
    const size_t ctx = size_t(std::max(0, r.context));
    const size_t moved = r.kv_host && ctx > twice_keep
        ? tqllm::prefill_mul_sat(tqllm::prefill_mul_sat(size_t(std::max(0, s.attention_layers)), ctx - twice_keep), kv_row) : 0;
    const size_t full = tqllm::prefill_context_bytes(r.context, 16, s.attention_layers, s.kv_heads, s.head_dim, s.index_dim, 4, 2048, s.kv_pos_bytes);
    const size_t multi_reserve = r.kv_unified ? size_t(256) : (r.context > 65536 ? size_t(2048) : size_t(256));
    return {full > moved ? full - moved : 0, (r.sequences > 1 ? multi_reserve : size_t(1024)) * kMiB};
}

// The longest prompt whose embeddings a multi-chunk prefill keeps on the host for the MTP catch-up; longer ones are read again.
constexpr int kKeptEmbeddingsMax = 262144;
// RAM the running server still takes after the load, beside `reserve` (what the prompt park leaves to the machine):
// the kept embeddings of one prompt and, per chat at its full context, the K/V rows that live on the host (`kv_host`, in the
// real format) and the indexer's raw keys. Unified memory (GB10): the K/V is device memory of the same RAM, which a request
// borrows from the expert banks, so it counts what the plan keeps beside the banks (auto_keep_bytes) and one chat's raw keys.
inline size_t host_keep_for_requests(const MemShape & s, const MemRun & r, bool unified, int hidden, size_t sequence_fixed, size_t reserve) {
    const size_t rows = size_t(std::max(0, r.context)), layers = size_t(std::max(0, s.attention_layers));
    const size_t kv_row = s.kv_pos_bytes ? s.kv_pos_bytes : size_t(2) * size_t(s.kv_heads) * size_t(s.head_dim) * 2;
    const size_t prompt = size_t(std::min(r.context, kKeptEmbeddingsMax)) * size_t(hidden) * sizeof(float);
    const size_t keys = rows * layers * size_t(s.index_dim) * sizeof(float);
    if (unified) return reserve + prompt + keys + auto_keep_bytes(r.sequences, sequence_fixed, context_keep(s, r).reserve);
    const size_t chats = r.kv_unified ? 1 : std::max<size_t>(1, r.sequences);
    return reserve + prompt + chats * (keys + (r.kv_host ? rows * layers * kv_row : 0));
}

// One sequence's attention K/V at `context` positions: per attention layer the K and V rows, the indexer's raw keys
// (fp32) and its pooled block scores (the per-layer part of prefill_context_bytes, without the shared QSA scratch).
inline size_t sequence_kv_bytes(const MemShape & s, int context, int ratio = 4) {
    const size_t ctx = size_t(std::max(0, context));
    const size_t kv_row = s.kv_pos_bytes ? s.kv_pos_bytes : size_t(2) * size_t(s.kv_heads) * size_t(s.head_dim) * 2;
    const size_t blocks = ctx / size_t(std::max(1, ratio));
    const size_t idx_bytes = s.kv_pos_bytes
        ? size_t(std::min<int64_t>(int64_t(ctx), 4168)) * size_t(s.index_dim) * 4 + blocks * size_t(s.index_dim) * 4
        : ctx * size_t(s.index_dim) * 4 + blocks * 4;
    return size_t(std::max(0, s.attention_layers)) * (ctx * kv_row + idx_bytes);
}

inline size_t sequence_kv_grow_bytes(const MemShape & s, size_t have_tokens, size_t need_tokens) {
    if (need_tokens <= have_tokens) return 0;
    const size_t want = sequence_kv_bytes(s, int(need_tokens));
    const size_t have = have_tokens ? sequence_kv_bytes(s, int(have_tokens)) : 0;
    return want > have ? want - have : 0;
}

// The state counted per sequence in the slots=auto keep: several sequences without the prompt cache keep what one short
// sequence measured (a request's K/V is sized by the request: a request that starts short of room shrinks the banks
// first, request_shrink_bytes); otherwise the full-context estimate, or the measurement when it is larger.
inline size_t keep_state(const MemShape & s, const MemRun & r, size_t state_estimate, size_t measured_state) {
    (void) s;
    return r.sequences > 1 && measured_state && (!r.caching || r.kv_unified) ? measured_state : std::max(state_estimate, measured_state);
}

// --kv-unified admission check: refuse a new request while other slots are running if combined active rows exceed the
// shared context budget (the server queues it until a running request finishes).
inline bool unified_kv_budget_exceeded(int running_others, size_t live_rows, size_t own_rows, size_t budget) noexcept {
    return running_others > 0 && live_rows + own_rows > budget;
}

// Several sequences: the fixed non-KV state (PLE histories, GDN state, MTP buffers, etc.) stripped of whatever
// lazy K/V pages the start-up probe itself allocated, so per-request shrink never double-counts K/V.
inline size_t extra_sequence_fixed_bytes(size_t measured_state, size_t probe_kv_bytes) {
    return measured_state > probe_kv_bytes ? measured_state - probe_kv_bytes : 0;
}

// Several sequences: the bytes the banks must give back before a request of `tokens` positions (prompt + max_tokens)
// starts, so its K/V and `state` (what a new sequence holds beside its K/V: PLE histories, GDN state, MTP; 0 when the
// slot keeps its sequence) fit beside the reserve; 0 when free memory already holds it.
inline size_t request_shrink_bytes(const MemShape & s, size_t tokens, size_t free, size_t reserve, size_t state = 0) {
    const size_t need = sequence_kv_bytes(s, int(tokens)) + state + reserve;
    return free >= need ? 0 : need - free;
}

// Unified single source of truth for request-time shrink: pulls reserve from context_keep(s, r), counts only
// unallocated K/V growth beyond `own_have` tokens when the slot already holds a live DecodeModel, and omits extra
// fixed state once the model exists.
inline size_t request_shrink_bytes(const MemShape & s, const MemRun & r, size_t tokens, size_t free,
                                   size_t seq_fixed, bool has_model, size_t own_have = 0) {
    const size_t kv_need = has_model ? sequence_kv_grow_bytes(s, own_have, tokens) : sequence_kv_bytes(s, int(tokens));
    const size_t need = kv_need + (has_model ? 0 : seq_fixed) + context_keep(s, r).reserve;
    return free >= need ? 0 : need - free;
}

// The copies of a sequence's recurrent state the prompt cache keeps beside it (message start, grid, selection block).
constexpr int kKeptStateCopies = 3;

// What the banks give back before the only running request starts, once the last request's buffers are released. `keep` is
// what regrow leaves free (regrow_keep_bytes): a short request makes that much room at once, so its banks are not rebuilt
// twice. That cushion alone never takes slots from a card that holds every expert: one slot less in a layer ends its fast
// decode path, and the turns that follow run on it (RTX 3090, 129K prompt: 1872 MB free, about 1566 MB needed, 112 MB of
// slots given back). `full_resident`: every expert has a slot and nothing released comes back in this request (host K/V
// gathers do). `state_copies`: kept state the shortfall does not count; without room for it the last lent bank could not
// come back after the prompt.
template <class ShortfallFn>
inline size_t lone_request_shrink_bytes(size_t free, size_t keep, size_t state_copies, bool full_resident, ShortfallFn && shortfall) {
    if (full_resident && !shortfall(free > state_copies ? free - state_copies : 0)) return 0;
    return std::max(shortfall(free), keep > free ? keep - free : 0);
}

// Rebuilding a smaller expert bank allocates its new contiguous buffers before freeing the old bank and rounds
// allocations up cleanly under CUDA, so a single shrink matching the exact shortfall can gain slightly less free VRAM
// than the logical slot-byte delta and still leave a concurrent slot a few MiB short. When `retry_if_short` is true,
// include half of `retry_pad_bytes` on the first shrink pass to clear minor CUDA alignment losses without a second
// rebuild, and retry up to 4 rounds with the full `retry_pad_bytes` margin if free memory still falls short,
// stopping immediately if no banks shrink or a padded retry yields no net gain.
constexpr int kMaxRequestShrinkRounds = 4;

inline size_t request_shrink_pad_bytes(int layers) noexcept {
    return size_t(std::max(1, layers)) * tqllm::kExpertBankMaxPadding;
}

template <class ShortfallFn, class ShrinkFn, class FreeFn>
inline bool shrink_banks_to_fit(size_t initial_free, bool retry_if_short, size_t retry_pad_bytes,
                                  ShortfallFn && shortfall, ShrinkFn && do_shrink, FreeFn && read_free) {
    size_t fr = initial_free;
    size_t rem = shortfall(fr);
    if (!rem) return true;
    const int max_rounds = retry_if_short ? kMaxRequestShrinkRounds : 1;
    for (int round = 0; round < max_rounds && rem > 0; ++round) {
        const size_t pad = !retry_if_short ? 0 : (round == 0 ? retry_pad_bytes / 2 : retry_pad_bytes);
        const size_t want = rem <= SIZE_MAX - pad ? rem + pad : SIZE_MAX;
        const int shrunk = do_shrink(want);
        if (shrunk <= 0) break;
        const size_t fr_next = read_free();
        rem = shortfall(fr_next);
        if (rem == 0) return true;
        if (round > 0 && fr_next <= fr) break;
        fr = fr_next;
    }
    return rem == 0;
}
// Several sequences: the K/V rows a new sequence allocates. With the prompt cache it is sized like one sequence's
// (cached_sequence_rows: the request plus room for the next turn) and a next turn that does not fit reads its prompt
// again; sizing every sequence to the slot context took ~1 GB per request from the banks (3090 np 4: 70 vs 105 tok/s).
inline size_t multi_sequence_rows(bool caching, size_t prompt, size_t max_tokens, size_t slot_context) {
    return caching ? cached_sequence_rows(prompt, max_tokens, slot_context) : std::min(prompt + max_tokens + 16, slot_context);
}
struct SlotPlan {
    size_t keep = 0;      // bytes kept free beside the banks (incl. the measured rebuild extra)
    int slots = 0;        // per layer
    bool tiers = false;   // banks sized to what is free after a long prompt (one sequence)
    int tier_a = 0;       // slots with a full context's state kept (reported)
    size_t tier_keep = 0; // what a refill leaves free
    int verify_min = 0;   // floor per layer: every distinct expert of the largest verify block
    int drafts = 0;       // one sequence: drafts once the slot count is known
    bool adaptive = false;
};

// Per-slot CUDA stream-ordered pool growth headroom on discrete multi-slot DFlash2 GPUs beyond warm-up free VRAM.
inline size_t multi_slot_pool_headroom(bool small_card, bool unified_memory, size_t sequences,
                                       bool has_drafter, size_t seq_state_bytes) noexcept {
    if (small_card || unified_memory || sequences <= 1 || !has_drafter) return 0;
    return sequences * seq_state_bytes;
}

struct IdleSlotOrder {
    size_t index = 0;
    uint64_t last_used = 0;
};

// Return idle cached slot indices sorted least-recently-used first (tie-broken by slot index).
inline std::vector<size_t> lru_idle_slot_order(std::vector<IdleSlotOrder> slots) {
    std::sort(slots.begin(), slots.end(), [](const IdleSlotOrder & a, const IdleSlotOrder & b) {
        return a.last_used != b.last_used ? a.last_used < b.last_used : a.index < b.index;
    });
    std::vector<size_t> order;
    order.reserve(slots.size());
    for (const auto & s : slots) order.push_back(s.index);
    return order;
}

// Compare idle-slot eviction cost vs bank-shrink cost: on full-resident discrete GPUs (slots >= experts),
// shrinking below all experts breaks zero-miss residency (~3K misses / steep decode loss), so park idle
// chats before breaking residency; on small/partial-bank cards, take from banks down to their floor first
// so a small request does not evict a 20K chat onto host RAM (+200-300 ms restore cost).
inline bool reclaim_idle_before_bank_shrink(bool small_card, int slots, int experts) noexcept {
    return !small_card && experts > 0 && slots >= experts;
}

// Keep budget without pool_headroom so batched_dflash_fits_after_banks does not double-count arena_decode and drafter.
inline size_t dflash_check_keep_bytes(size_t auto_keep, size_t pool_headroom) noexcept {
    return auto_keep > pool_headroom ? auto_keep - pool_headroom : auto_keep;
}

// Post-bank head / embedding upload check on multi-slot discrete cards: returns 1 when this rank still has
// enough room (or is a small card / already at the 1-slot floor), 0 when free VRAM dropped below `need`.
// Under --split layer every rank votes with this flag and runs split_min (logical AND), so every rank enters
// size_banks together whenever ANY rank fell short.
inline int post_bank_room_ok(bool small_card, int slots, size_t free_after, size_t need) noexcept {
    return (small_card || slots <= 1 || free_after >= need) ? 1 : 0;
}

template <class MinAll>
inline bool post_bank_needs_resize(bool small_card, int slots, size_t free_after, size_t need, MinAll && min_all) {
    int enough_room = post_bank_room_ok(small_card, slots, free_after, need);
    min_all(enough_room);
    return enough_room == 0;
}

// Keep budget beside expert banks at start-up: includes shared --context K/V once when --kv-unified shares one
// context across slots (so measured per-slot probe state does not drop long-context K/V to ~8 MiB) plus pool_headroom.
inline size_t auto_plan_keep_bytes(const MemRun & r, size_t state_estimate, size_t measured_keep_state,
                                   size_t reserve, size_t extra = 0) {
    if (r.small_card) return small_card_auto_keep_bytes(r.dflash) + extra;
    size_t keep = auto_keep_bytes(r.sequences, measured_keep_state, reserve);
    if (r.kv_unified && r.sequences > 1) keep += state_estimate;
    return keep + r.pool_headroom + extra;
}

// Compute per-slot kv_host_keep from the post-bank memory plan when every trunk expert bank fits on the device.
// Partial-bank loads (slots < s.experts) keep the baseline window so expert slots keep all surplus VRAM.
// Full-bank loads size the peak resident device K/V window (kv_device_rows: 2 * keep * world + kPrefillChunkMax per
// slot) from free VRAM left after the memory plan's runtime reserve, per-slot fixed non-KV state, QSA indexer/scratch
// state, shared host-KV gather buffers, pending MTP bank bytes, and one VMM page of rounding per K/V plane.
// Explicit MemRun::kv_host_keep >= 0 or TQFN_KV_HOST_KEEP env override always wins.
inline int plan_kv_host_keep(const MemShape & s, const MemRun & r, size_t free_after_banks, int slots,
                             size_t seq_fixed = 0, int mtp_attn_layers = 0, size_t mtp_unbuilt_bytes = 0,
                             int kv_cards = 1, const char * env = nullptr) {
    const int base_default = r.kv_host_keep >= 0
        ? r.kv_host_keep
        : default_kv_host_keep(r.small_card, nullptr, s.kv_pos_bytes);
    int planned = base_default;
    if (r.kv_host_keep < 0 && r.kv_host && r.context > 0 && s.attention_layers > 0 &&
        s.experts > 0 && slots >= s.experts) {
        const size_t nseq = std::max<size_t>(1, r.sequences);
        const size_t world = size_t(std::max(1, kv_cards));
        const size_t bf16_row = size_t(2) * size_t(std::max(0, s.kv_heads)) * size_t(std::max(0, s.head_dim)) * 2;
        const size_t trunk_row = s.kv_pos_bytes ? s.kv_pos_bytes : bf16_row;
        const size_t mtp_layers = size_t(std::max(0, mtp_attn_layers));
        const size_t row_all = tqllm::prefill_add_sat(
            tqllm::prefill_mul_sat(size_t(s.attention_layers), trunk_row),
            tqllm::prefill_mul_sat(mtp_layers, bf16_row));
        if (row_all > 0) {
            const size_t ck_reserve = context_keep(s, r).reserve;
            const size_t auto_floor = auto_plan_keep_bytes(r, 0, 0, ck_reserve);
            const size_t reserve_bytes = std::max(ck_reserve, auto_floor);
            const size_t seq_fixed_total = tqllm::prefill_mul_sat(nseq, seq_fixed);

            const auto non_kv_for = [&](int ctx_tokens) {
                const size_t full = tqllm::prefill_context_bytes(
                    ctx_tokens, 16, s.attention_layers, s.kv_heads, s.head_dim, s.index_dim, 4, 2048, s.kv_pos_bytes);
                const size_t kv = tqllm::prefill_mul_sat(
                    tqllm::prefill_mul_sat(size_t(s.attention_layers), size_t(std::max(0, ctx_tokens))), trunk_row);
                const size_t trunk_idx = full > kv ? full - kv : 0;
                const size_t mtp_idx = tqllm::prefill_mul_sat(
                    mtp_layers, tqllm::prefill_index_bytes(ctx_tokens, s.index_dim, 4, 0, 1));
                return tqllm::prefill_add_sat(trunk_idx, mtp_idx);
            };
            const size_t non_kv_one = non_kv_for(r.context);
            const int split_ctx = std::max(1, int(size_t(r.context) / nseq));
            const size_t non_kv_attn = r.kv_unified
                ? std::max(non_kv_one, tqllm::prefill_mul_sat(nseq, non_kv_for(split_ctx)))
                : tqllm::prefill_mul_sat(nseq, non_kv_one);

            // Quantized trunk K/V holds BF16 dense_k/dense_v side buffers up to dense_kv_caps(cap, sparse_from);
            // warm-up / multi-slot probes only measured dense_kv_caps(1024, sparse_from) inside seq_fixed.
            const auto dense_bytes_for = [&](int ctx_tokens) -> size_t {
                if (s.kv_pos_bytes == 0 || s.kv_pos_bytes == bf16_row || bf16_row == 0) return 0;
                const int sparse_from = std::max(2048, r.qsa_from);
                const size_t rounded = (size_t(std::max(1, ctx_tokens)) + 1023) / 1024 * 1024;
                const int full_cap = int(std::min<size_t>(rounded, size_t(INT_MAX)));
                const int full_dense = dense_kv_caps(full_cap, sparse_from).alloc_rows;
                const int warm_dense = seq_fixed ? dense_kv_caps(1024, sparse_from).alloc_rows : 0;
                const size_t extra_dense = full_dense > warm_dense ? size_t(full_dense - warm_dense) : 0;
                return tqllm::prefill_mul_sat(
                    tqllm::prefill_mul_sat(size_t(s.attention_layers), extra_dense), bf16_row);
            };
            const size_t dense_one = dense_bytes_for(r.context);
            const size_t dense_grow_bytes = r.kv_unified
                ? std::max(dense_one, tqllm::prefill_mul_sat(nseq, dense_bytes_for(split_ctx)))
                : tqllm::prefill_mul_sat(nseq, dense_one);

            const int max_cells = qsa_host_gather_max_cells(r.context, r.context);
            const int dec_rows = qsa_gather_rows(kQsaGatherDecodeQueries);
            size_t gather_bytes = qsa_gather_plan_bytes(
                s.attention_layers, trunk_row, kQsaGatherCacheRows, max_cells, kQsaGatherDecodeQueries);
            if (mtp_layers > 0 && bf16_row > 0) {
                const size_t mtp_gather = qsa_gather_alloc_bytes(
                    bf16_row, kQsaGatherCacheRows, dec_rows, false, kQsaGatherDecodeQueries, max_cells);
                gather_bytes = tqllm::prefill_add_sat(gather_bytes, mtp_gather);
            }

            const size_t kv_planes = tqllm::prefill_mul_sat(nseq, 2 * (size_t(s.attention_layers) + mtp_layers));
            const size_t vmm_round_bytes = tqllm::prefill_mul_sat(kv_planes, kKvPageBytes);

            size_t overhead = tqllm::prefill_add_sat(reserve_bytes, seq_fixed_total);
            overhead = tqllm::prefill_add_sat(overhead, non_kv_attn);
            overhead = tqllm::prefill_add_sat(overhead, dense_grow_bytes);
            overhead = tqllm::prefill_add_sat(overhead, gather_bytes);
            overhead = tqllm::prefill_add_sat(overhead, vmm_round_bytes);
            overhead = tqllm::prefill_add_sat(overhead, mtp_unbuilt_bytes);

            if (free_after_banks > overhead) {
                const size_t surplus = free_after_banks - overhead;
                const size_t per_slot_rows = (surplus / nseq) / row_all;
                const size_t decode_rows = per_slot_rows > size_t(kPrefillChunkMax)
                    ? per_slot_rows - size_t(kPrefillChunkMax) : 0;
                const size_t cand = decode_rows / (2 * world);
                size_t capped = std::min<size_t>(cand, size_t(INT_MAX / 4));
                const size_t vmm_rows = size_t(r.context);
                const bool keeps_others = nseq > 1 && r.caching;
                if (!r.mma_m16n8 &&
                    kv_vmm_pages(false, vmm_rows, size_t(std::max(0, base_default)), int(world), keeps_others) &&
                    !kv_vmm_pages(false, vmm_rows, capped, int(world), keeps_others)) {
                    capped = std::min(capped, (vmm_rows - 1) / (2 * world));
                }
                if (capped > size_t(planned)) planned = int(capped);
            }
        }
    }
    return int(tqllm::parse_env_int(env, planned, 0, INT_MAX));
}

// Under --split layer with an explicit manifest slot count (!slots_auto && !small_card), fit_max_slots checks
// context_keep(full_shape, run) against each rank's free VRAM. Retain planned_keep whenever admission passes,
// and only step it down to the largest admissible window when context_keep would exceed free_after_banks.
inline int bound_split_explicit_kv_keep(int planned_keep, const MemShape & full_shape, const MemRun & r_base,
                                        size_t free_after_banks, int slots, bool split, bool slots_auto,
                                        const char * env = nullptr) {
    if (!split || slots_auto || r_base.small_card || r_base.kv_host_keep >= 0 || tqllm::parse_env_int(env, -1) >= 0)
        return planned_keep;
    auto fits = [&](int cand) {
        MemRun rc = r_base;
        rc.kv_host_keep = cand;
        const ContextKeep ck = context_keep(full_shape, rc);
        return free_after_banks >= tqllm::prefill_add_sat(ck.state, ck.reserve);
    };
    (void) slots;
    if (fits(planned_keep)) return planned_keep;
    const int base_default = default_kv_host_keep(r_base.small_card, nullptr, full_shape.kv_pos_bytes);
    if (planned_keep <= base_default || !fits(base_default)) return std::min(planned_keep, base_default);
    int lo = base_default, hi = planned_keep;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (fits(mid)) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

struct RankKvKeepVote {
    bool own_banks_full = false;
    int base_keep = 0;
    int planned_keep = 0;
};

// Agree on kv_host_keep across --split layer ranks without lowering any rank's local baseline when expansion is
// ineligible: expand only when every rank holds 100% of its owned banks resident and the agreed window is at least
// every rank's local default; otherwise each rank keeps its own baseline.
template <class MinAll>
inline int resolve_rank_kv_host_keep(const RankKvKeepVote & local, bool split, const char * env, MinAll && min_all) {
    const bool env_set = tqllm::parse_env_int(env, -1) >= 0;
    int eligible = (!env_set && local.own_banks_full && local.planned_keep > local.base_keep) ? 1 : 0;
    int agreed = local.planned_keep;
    if (split) {
        min_all(eligible);
        min_all(agreed);
        int no_regression = (eligible && agreed >= local.base_keep) ? 1 : 0;
        min_all(no_regression);
        eligible = no_regression;
    }
    if (env_set) return local.planned_keep;
    return eligible ? agreed : local.base_keep;
}

// The fewest slots a bank may shrink to with `sequences` running: the experts of the largest verify step batch_drafts allows
// with the smallest planned bank, for any number of them active, each routing to different experts. A smaller bank would
// lower the drafts. dflash_block: DFlash2 drafts (0: MTP), whose batched steps are shorter (dflash_batch_drafts); alone it
// drafts a block, held here to kCopyWideMid. Banks with every expert (smallest_bank == experts) may shrink too, to the
// drafts of a bank that lacks one.
inline int bank_floor_slots(int sequences, int drafts, int topk, int smallest_bank, int experts, int dflash_block = 0) {
    const int partial = std::min(smallest_bank, experts - 1), offered = dflash_block > 0 ? dflash_block - 1 : drafts;
    int need = verify_slot_min(dflash_block > 0 ? std::max(drafts, std::min(offered, kCopyWideMid)) : drafts, topk);
    for (int active = 2; active <= sequences; ++active) {
        int d = batch_drafts(active, offered, topk, partial, experts);
        if (d > 0 && dflash_block > 0) d = dflash_batch_drafts(active, d, true);
        need = std::max(need, active * (d + 1) * topk);
    }
    return need;
}

// Drafts of a step one sequence runs alone while other slots exist, of the `offered` (a copy window has 7 with --exact on,
// a DFlash2 block 15): as many as fit the smallest bank when every row routes to different experts, or the step may take the
// waves path and change the text (F39). A bank can be smaller than its floor: another request's K/V leaves np x topk slots.
// A copy that does not fit goes back to the request's own `drafts` (each other length would be one more step graph).
inline int solo_drafts_held(int offered, int drafts, int topk, int fewest, int experts) {
    if (offered <= 0 || fewest >= experts || (offered + 1) * topk <= fewest) return offered;
    const int fit = std::max(0, fewest / topk - 1);
    return std::min(offered, drafts > 0 ? std::min(fit, drafts) : fit);
}

// slots=auto: free = device memory free with no bank, extra = what rebuilding the banks took beyond the slots (measured
// by the engine's rounds), slot_bytes = one slot in every layer. Drafts: one sequence drafts adaptively (up to 5, or 7
// when every expert is resident), a CPU pool's row budget caps the block (4 rows: 3 drafts, and the verify floor follows);
// several sequences keep the manifest's count (batch_drafts trims them per step).
inline SlotPlan auto_slot_plan(const MemShape & s, const MemRun & r, size_t free, size_t slot_bytes, size_t measured_state,
                               size_t extra = 0) {
    SlotPlan p;
    const ContextKeep ck = context_keep(s, r);
    const size_t state = keep_state(s, r, ck.state, measured_state);
    p.keep = auto_plan_keep_bytes(r, ck.state, state, ck.reserve, extra);
    p.slots = tqllm::auto_expert_slots(free, p.keep, slot_bytes, s.experts);
    p.drafts = r.manifest_drafts;
    if (r.sequences == 1) {
        const DraftPlan d = one_sequence_drafts(r.manifest_drafts, r.pool_rows, false);
        p.drafts = auto_slot_drafts(r.manifest_drafts, d.drafts, p.slots, s.experts, r.pool_rows);
        p.adaptive = d.adaptive;
    }
    p.tiers = slot_tiers(false);
    if (p.tiers) {
        p.tier_a = std::min(p.slots, tqllm::auto_expert_slots(free, state + ck.reserve + 256 * kMiB + extra, slot_bytes, s.experts));
        p.tier_keep = lent_refill_keep_bytes(r.small_card, r.sequences, p.slots, s.experts, r.dflash);
        p.verify_min = bank_floor_slots(int(r.sequences), p.drafts, s.topk, p.slots, s.experts);
    }
    return p;
}

// After the banks are built: a full context must fit beside them. slots=auto (and small cards) keep only the reserve on
// purpose and let a long prompt borrow banks; a fixed slot count that cannot hold the context is refused with the most
// slots that would. Returns -1 when it fits or borrowing covers it, else the largest slot count to suggest.
inline int fit_max_slots(const ContextKeep & k, size_t free_after_banks, bool slots_auto, bool small_card, int slots,
                         size_t bank_bytes) {
    if (free_after_banks >= k.state + k.reserve || slots_auto || small_card) return -1;
    const size_t per_slot = bank_bytes / size_t(std::max(1, slots));
    const int drop = per_slot ? int((k.state + k.reserve - free_after_banks + per_slot - 1) / per_slot) : slots;
    return std::max(0, slots - drop);
}

// Host RAM of a request that starts a new sequence. keep: what the expert tier leaves available for it (a prompt past
// kLongPromptHost also keeps its rows and K/V tail). start: what its K/V pages and the indexer's keys take layer by layer
// in the first chunk; every layer's keys ask for kHostRamKeep left over (qsa_host_pool.hpp), so a prompt with less than
// start + kHostRamKeep available fails after some of its layers (32 GB RAM, --np 2, 91K beside a running reply).
struct RequestHostRam {
    uint64_t keep = 0, start = 0;
    bool fits(uint64_t available) const { return !start || !available || available >= start + tqllm::kHostRamKeep; }  // 0: not known
};
constexpr size_t kLongPromptHost = 16384;
// kv_keep: positions whose K/V stays on the device (0: all). kv_host_row, index_row: bytes of one sequence row on the host,
// all attention layers. new_state: the K/V is allocated for this request. ring: what the prefill stream ring still lacks
inline RequestHostRam request_host_ram(size_t prompt, size_t count, size_t seq_rows, bool new_state, uint64_t rows_per_token,
                                       uint64_t kv_per_token, uint64_t kv_keep, uint64_t kv_host_row, uint64_t index_row, uint64_t ring) {
    const bool long_prompt = prompt > kLongPromptHost;
    const uint64_t tokens = uint64_t(prompt + count), prompt_host = prompt_host_bytes(tokens, rows_per_token, kv_per_token, kv_keep);
    RequestHostRam r;
    const uint64_t own = new_state ? sequence_host_bytes(seq_rows, kv_host_row, index_row, long_prompt ? prompt_host - tokens * rows_per_token : 0) : 0;
    r.keep = host_tier_keep(long_prompt, prompt_host) + own + ring;
    r.start = new_state ? sequence_host_bytes(seq_rows, kv_host_row, index_row, 0) : 0;
    return r;
}
// Host bytes of one sequence row, all attention layers whose state this rank holds: its trunk layers in their K/V format, and
// the MTP layer when it drafts with it. That one keeps BF16 rows whatever the trunk uses. index: the raw keys of one layer
struct HostRowBytes { uint64_t kv = 0, index = 0; };
inline HostRowBytes request_host_rows(int trunk_here, uint64_t trunk_kv, bool mtp_here, uint64_t bf16_kv, uint64_t index) {
    return {uint64_t(trunk_here) * trunk_kv + (mtp_here ? bf16_kv : 0), uint64_t(trunk_here + (mtp_here ? 1 : 0)) * index};
}
// A new sequence starts on the memory as the last one left it: every bank at its target, nothing that wants device room, and
// (tier_settled, asked last) the expert tier's chunks as this request needs them
template <class Settled>
inline bool start_keeps_memory(bool banks_grow, bool gathers_go, bool copies_missing, Settled tier_settled) {
    return !banks_grow && !gathers_go && !copies_missing && tier_settled();
}
// The host RAM a request finds beside running ones once the tier has given back all it can (`chunks` bytes). Buffers of
// finished requests that wait for reuse are given back before it is refused, not when it fits without that
template <class Available, class Reclaim>
inline uint64_t most_host_ram(const RequestHostRam & ram, uint64_t chunks, Available available, Reclaim reclaim) {
    const auto most = [&]() -> uint64_t { const uint64_t now = available(); return now ? now + chunks : 0; };
    const uint64_t first = most();
    if (ram.fits(first)) return first;
    reclaim();
    return most();
}

// Whether startup fills partial GPU expert banks (slots < experts): discrete cards with packed experts or a warmed
// host tier DMA from pinned RAM in ~0.2 s (0 disk reads); unified memory and unwarmed tiers skip partial banks.
inline bool preload_partial_banks(bool unified_memory, bool has_tier, int tier_warmed, bool has_expert_profile) noexcept {
    return !unified_memory && (!has_tier || tier_warmed > 0) && !has_expert_profile;
}

struct HostTierCap {
    bool pack_pin = true;
    bool capped = false;
    int64_t cap_mb = -1;       // -1 = uncapped, 0 = disabled, >0 = explicit cap in MiB
    uint64_t cap_bytes = 0;    // uint64_t(cap_mb) << 20 when capped
    int elastic_chunks(int default_chunks) const noexcept { return capped ? 0 : default_chunks; }
    uint64_t clamp_budget(uint64_t bytes) const noexcept { return capped ? std::min<uint64_t>(bytes, cap_bytes) : bytes; }
};

// Couple TQFN_PACK_PIN and TQFN_HOST_TIER_MB:
// - Explicit TQFN_HOST_TIER_MB >= 0 caps the host tier budget and disables elastic chunks.
// - TQFN_PACK_PIN=0 with TQFN_HOST_TIER_MB unset (< 0) implies cap_mb = 0 so disabling the pinned pack alone
//   never fills RAM with HostExpertTier or drops GGUF pages via POSIX_FADV_DONTNEED.
// - Default (pack_pin=true, host_tier_mb < 0) leaves the tier uncapped and elastic chunks enabled.
inline HostTierCap resolve_host_tier_cap(bool pack_pin, int64_t host_tier_mb) noexcept {
    HostTierCap out;
    out.pack_pin = pack_pin;
    if (host_tier_mb >= 0) {
        out.capped = true;
        out.cap_mb = host_tier_mb;
        out.cap_bytes = uint64_t(host_tier_mb) << 20;
    } else if (!pack_pin) {
        out.capped = true;
        out.cap_mb = 0;
        out.cap_bytes = 0;
    }
    return out;
}

struct HostTierSizing {
    uint64_t budget_bytes = 0;
    size_t base_bytes = 0;
    int fixed_chunks = 0;
    int elastic_chunks = 0;
};

// Pure sizing of the host expert tier base buffer, fixed chunks, and elastic chunks under HostTierCap.
// Clamps budget_bytes before callers compute full_base_bytes max_base so base + fixed_chunks * chunk never exceeds cap_bytes.
inline HostTierSizing plan_host_tier_sizing(const HostTierCap & cap, uint64_t raw_budget_bytes,
                                            uint64_t total_expert_bytes, uint64_t owned_experts,
                                            uint64_t mean_expert_bytes, int want_blocks,
                                            size_t min_tier_bytes, size_t least_bytes,
                                            size_t chunk_bytes, int default_elastic_chunks) noexcept {
    HostTierSizing out;
    out.elastic_chunks = cap.elastic_chunks(default_elastic_chunks);
    out.budget_bytes = cap.clamp_budget(raw_budget_bytes);
    if (cap.capped && cap.cap_bytes == 0) return out;
    const bool want_all = owned_experts && uint64_t(std::max(0, want_blocks)) == owned_experts;
    uint64_t bytes = want_all
        ? std::min<uint64_t>(total_expert_bytes, out.budget_bytes)
        : tqllm::prefill_mul_sat(uint64_t(std::max(0, want_blocks)), mean_expert_bytes);
    bytes = cap.clamp_budget(bytes);
    if (bytes < min_tier_bytes) return out;
    out.fixed_chunks = (chunk_bytes && bytes > least_bytes) ? int((bytes - least_bytes) / chunk_bytes) : 0;
    out.base_bytes = size_t(bytes - uint64_t(out.fixed_chunks) * uint64_t(chunk_bytes));
    return out;
}

// Whether auto long-context KV selection (> 48K picking qsa-q8 / qsa-q8q4) may run.
// Preserves main's behavior when no switches are set and the pack did not fit (pack_pin=true, packed_layers=0):
// only allows the non-pack bank-size estimate when the user explicitly set TQFN_PACK_PIN=0.
inline bool auto_kv_long_eligible(bool unified_memory, bool exact_strict, size_t sequences,
                                  uint32_t context, bool slots_auto, bool has_packed_layers,
                                  bool pack_pin, bool has_bank_size_estimate) noexcept {
    return !unified_memory && !exact_strict && sequences == 1 && context > 49152 &&
           slots_auto && (has_packed_layers || !pack_pin) && has_bank_size_estimate;
}

}  // namespace tqllm::flashnext
