// DeepSeek-V4.1 Engram CLOCK-frequency row cache (FP32 & compact MXFP8/MXFP8_BLK/BF16) and prefetch unit tests (no CUDA).
#include "ds41_engram.hpp"
#include "gguf.hpp"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace tqllm;

namespace {

void check(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error("ds41_engram_cache FAIL: " + msg);
}

void test_row_cache_exact_and_concurrent() {
    std::atomic<int> gather_calls{0};
    std::atomic<size_t> gathered_rows{0};
    GgufFile g;
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {4, 64};
    t.gather = [&](const std::vector<uint64_t> & rows, float * dst) {
        gather_calls.fetch_add(1, std::memory_order_relaxed);
        gathered_rows.fetch_add(rows.size(), std::memory_order_relaxed);
        for (size_t i = 0; i < rows.size(); ++i) {
            for (int c = 0; c < 4; ++c) dst[i * 4 + size_t(c)] = float(rows[i]) + 0.3254547119140625f + float(c) * 0.01f;
        }
    };
    g.tensors.emplace("virt.weight", std::move(t));
    Ds41RowReader rr;
    rr.open(g, "virt.weight");

    // Capacity below 16 rows disables caching cleanly; oversized budget caps to num_rows_.
    rr.set_cache_bytes(4u * 4u * sizeof(float));
    check(rr.cache_capacity_rows() == 0 && rr.cache_bytes() == 0, "sub-minimum cache size disables caching");
    rr.set_cache_bytes(size_t(1) << 20);
    check(rr.cache_capacity_rows() == 64 && rr.cache_bytes() == 64u * 4u * sizeof(float),
          "oversized cache budget caps at table num_rows");

    // Enable bounded exact FP32 cache of 16 rows.
    rr.set_cache_bytes(16u * 4u * sizeof(float));
    check(rr.cache_capacity_rows() == 16 && rr.cache_bytes() == 16u * 4u * sizeof(float),
          "cache capacity and byte accounting exact");

    // Batch with duplicates {3, -1, 3, 5}: only 2 unique disk reads, 3 cache misses, negative row zeroed.
    const int64_t batch1[4] = {3, -1, 3, 5};
    std::vector<float> c_f32(16), c_bf16(16);
    rr.gather_f32(batch1, 4, c_f32.data(), false);
    check(gather_calls.load() == 1 && gathered_rows.load() == 2 && rr.cache_misses() == 3 && rr.cache_hits() == 0,
          "cache deduplicates misses in one gather");

    // Second call hits cache with 0 disk gathers and applies BF16 rounding cleanly from cached exact FP32.
    rr.gather_f32(batch1, 4, c_bf16.data(), true);
    check(gather_calls.load() == 1 && rr.cache_hits() == 3, "second gather hits cache");
    check(c_f32[0] == 3.3254547119140625f && c_f32[4] == 0.0f && c_f32[8] == 3.3254547119140625f &&
          c_f32[12] == 5.3254547119140625f, "cached FP32 matches exact values");
    check(c_bf16[0] == 3.328125f && c_bf16[4] == 0.0f && c_bf16[12] == 5.3125f,
          "cached BF16 rounding matches uncached bit-for-bit");

    // Warm row 3 (ref saturates), then scan 20 cold rows -> row 3 stays hot while 1-shot rows evict.
    for (int rep = 0; rep < 3; ++rep) {
        const int64_t r3[1] = {3};
        std::vector<float> tmp(4);
        rr.gather_f32(r3, 1, tmp.data(), false);
    }
    std::vector<int64_t> scan(20);
    for (int i = 0; i < 20; ++i) scan[size_t(i)] = 10 + i;
    std::vector<float> scan_out(20 * 4);
    rr.gather_f32(scan.data(), 20, scan_out.data(), false);
    for (int i = 0; i < 20; ++i)
        check(scan_out[size_t(i) * 4] == float(10 + i) + 0.3254547119140625f, "CLOCK eviction returns exact values");
    const int calls_before_r3 = gather_calls.load();
    {
        const int64_t r3[1] = {3};
        std::vector<float> tmp(4);
        rr.gather_f32(r3, 1, tmp.data(), false);
        check(gather_calls.load() == calls_before_r3 && tmp[0] == 3.3254547119140625f,
              "CLOCK-frequency retains hot row 3 across cold scan");
    }

    // Concurrent reads from 2 threads are race-free and bit-identical.
    std::atomic<bool> ok{true};
    auto thr_fn = [&](int base) {
        for (int iter = 0; iter < 50; ++iter) {
            const int64_t ids[3] = {base + (iter % 8), -1, (iter + 1) % 32};
            std::vector<float> out(12);
            rr.gather_f32(ids, 3, out.data(), false);
            if (out[0] != float(ids[0]) + 0.3254547119140625f || out[4] != 0.0f ||
                out[8] != float(ids[2]) + 0.3254547119140625f)
                ok.store(false, std::memory_order_relaxed);
        }
    };
    std::thread t1(thr_fn, 0), t2(thr_fn, 4);
    t1.join();
    t2.join();
    check(ok.load(), "concurrent cached gather exact across threads");
}

void test_gather_threads_and_file_page_drop() {
    check(ds41_engram_gather_threads(1, 20) == 1 &&
          ds41_engram_gather_threads(7, 20) == 1 &&
          ds41_engram_gather_threads(8, 1) == 1 &&
          ds41_engram_gather_threads(8, 20) == 2 &&
          ds41_engram_gather_threads(24, 20) == 3 &&
          ds41_engram_gather_threads(64, 20) == 8 &&
          ds41_engram_gather_threads(200, 20) == 16 &&
          ds41_engram_gather_threads(1024, 48) == 32,
          "ds41_engram_gather_threads parallelizes short gathers (>=8 rows) and scales up to 16..32 threads");

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto path = (tmp_dir / ("ds41_engram_test_" + std::to_string(os::process_id()) + ".bin")).string();
    struct Cleanup {
        std::string p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
    } cleanup{path};

    constexpr int cols = 32, nrows = 128;
    std::vector<float> table(size_t(nrows) * size_t(cols));
    for (int r = 0; r < nrows; ++r)
        for (int c = 0; c < cols; ++c)
            table[size_t(r) * size_t(cols) + size_t(c)] = float(r * 10 + c) + 0.125f;
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(table.data()), std::streamsize(table.size() * sizeof(float)));
    }

    GgufFile g;
    g.path = path;
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {uint64_t(cols), uint64_t(nrows)};
    t.offset = 0;
    t.bytes = table.size() * sizeof(float);
    g.tensors.emplace("per_layer_token_embd.weight", std::move(t));

    Ds41RowReader rr;
    rr.open(g, "per_layer_token_embd.weight");
    rr.set_cache_bytes(16u * size_t(cols) * sizeof(float));
    rr.set_drop_period_bytes(8u * 4096u);

    // Gather 48 unsorted rows with duplicates and -1 sentinels (exercises persistent worker pool + periodic page drop).
    std::vector<int64_t> query(48);
    for (size_t i = 0; i < query.size(); ++i)
        query[i] = (i % 7 == 0) ? -1 : int64_t((i * 19 + 5) % nrows);
    std::vector<float> got(query.size() * size_t(cols));
    rr.gather_f32(query.data(), query.size(), got.data(), false);
    for (size_t i = 0; i < query.size(); ++i) {
        const int64_t r = query[i];
        for (int c = 0; c < cols; ++c) {
            const float want = (r < 0) ? 0.0f : table[size_t(r) * size_t(cols) + size_t(c)];
            check(got[i * size_t(cols) + size_t(c)] == want, "file-backed parallel gather exact match");
        }
    }
#if defined(__linux__)
    check(rr.cache_drops() >= 1, "periodic POSIX_FADV_DONTNEED page-cache drop fired on file-backed row reader");
#endif

    // Concurrent file-backed gathers from 3 threads (exercises pool try_lock + fallback concurrency).
    std::atomic<bool> conc_ok{true};
    auto worker = [&](int seed) {
        for (int it = 0; it < 20; ++it) {
            std::vector<int64_t> q(24);
            for (size_t i = 0; i < q.size(); ++i) q[i] = int64_t((seed * 13 + it * 7 + int(i) * 5) % nrows);
            std::vector<float> out(q.size() * size_t(cols));
            rr.gather_f32(q.data(), q.size(), out.data(), false);
            for (size_t i = 0; i < q.size(); ++i) {
                if (out[i * size_t(cols)] != table[size_t(q[i]) * size_t(cols)])
                    conc_ok.store(false, std::memory_order_relaxed);
            }
        }
    };
    std::thread w0(worker, 1), w1(worker, 2), w2(worker, 3);
    w0.join(); w1.join(); w2.join();
    check(conc_ok.load(), "concurrent file-backed parallel gathers exact across threads");
}

void test_compact_mxfp8_cache_and_prefetch() {
    // 256-col GGML_MXFP8 table covering all 256 E4M3 codes (incl. NaN, -0, subnormals) and critical E8M0 scales
    // (0x00..0x03 subnormals where round_bf16 differs from exact FP32, normal scales, and high 246..254 exponents).
    constexpr int cols = 256;
    constexpr int nrows = 800;
    constexpr size_t raw_b = cols + cols / 32;  // 264 B/row
    std::vector<uint8_t> table_raw(size_t(nrows) * raw_b);
    for (int r = 0; r < nrows; ++r) {
        uint8_t * rp = table_raw.data() + size_t(r) * raw_b;
        for (int c = 0; c < cols; ++c) rp[c] = uint8_t((c + r * 7) & 0xFF);
        for (int g = 0; g < cols / 32; ++g) {
            const int idx = (r * 8 + g) % 16;
            rp[cols + g] = idx < 4 ? uint8_t(idx) : (idx < 12 ? uint8_t(118 + idx) : uint8_t(234 + idx));
        }
    }
    auto decode_ref = [&](uint64_t row, float * dst) {
        const uint8_t * rp = table_raw.data() + size_t(row) * raw_b;
        for (int c = 0; c < cols; ++c) {
            const int b = rp[c];
            const int sg = b >> 7, e = (b >> 3) & 15, m = b & 7;
            const float v = (e == 15 && m == 7) ? NAN
                          : (e == 0 ? (float(m) / 8.0f) * std::ldexp(1.0f, -6)
                                    : (1.0f + float(m) / 8.0f) * std::ldexp(1.0f, e - 7));
            const float sc = std::ldexp(1.0f, int(rp[cols + c / 32]) - 127);
            dst[c] = (sg ? -v : v) * sc;
        }
    };

    std::atomic<int> f32_calls{0}, raw_calls{0};
    std::atomic<size_t> raw_rows{0};
    GgufFile g;
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {uint64_t(cols), uint64_t(nrows)};
    t.gather = [&](const std::vector<uint64_t> & rows, float * dst) {
        f32_calls.fetch_add(1, std::memory_order_relaxed);
        for (size_t i = 0; i < rows.size(); ++i) decode_ref(rows[i], dst + i * size_t(cols));
    };
    t.gather_raw_type = GGML_MXFP8;
    t.gather_raw = [&](const std::vector<uint64_t> & rows, uint8_t * dst) {
        raw_calls.fetch_add(1, std::memory_order_relaxed);
        raw_rows.fetch_add(rows.size(), std::memory_order_relaxed);
        for (size_t i = 0; i < rows.size(); ++i)
            std::memcpy(dst + i * raw_b, table_raw.data() + size_t(rows[i]) * raw_b, raw_b);
    };
    g.tensors.emplace("per_layer_token_embd.weight", std::move(t));

    // Uncached reference reader (cache_bytes = 0) for bitwise parity (incl. NaN & subnormal bf16 rounding).
    Ds41RowReader ref_rr;
    ref_rr.open(g, "per_layer_token_embd.weight");

    // Unopened reader: set_cache_bytes and prefetch_rows must be safe no-ops.
    {
        Ds41RowReader unopened;
        unopened.set_cache_bytes(64u << 10);
        const int64_t r0 = 0;
        unopened.prefetch_rows(&r0, 1);
        check(unopened.cache_capacity_rows() == 0 && unopened.cache_bytes() == 0,
              "unopened Ds41RowReader ignores set_cache_bytes and prefetch_rows");
    }

    // Overflow & boundary budget checks: SIZE_MAX caps cleanly to nrows; 0 disables.
    Ds41RowReader ovf_rr;
    ovf_rr.open(g, "per_layer_token_embd.weight");
    ovf_rr.set_cache_bytes(std::numeric_limits<size_t>::max());
    check(ovf_rr.cache_capacity_rows() == size_t(nrows), "compact set_cache_bytes(SIZE_MAX) caps cleanly to nrows");
    ovf_rr.set_cache_bytes(0);
    check(ovf_rr.cache_capacity_rows() == 0 && ovf_rr.cache_bytes() == 0, "set_cache_bytes(0) disables cache");

    // Compact cached reader: 256 KiB budget would hold only 256 FP32 rows, but holds all 800 compact MXFP8 rows
    // (including full hash-table metadata strictly within budget; 75% prefetch cap = 600 >= 560 unique query rows).
    constexpr size_t kBudget = 256u << 10;
    Ds41RowReader rr;
    rr.open(g, "per_layer_token_embd.weight");
    rr.set_cache_bytes(kBudget);
    check(rr.cache_capacity_rows() >= 760 && rr.cache_capacity_rows() <= size_t(nrows),
          "compact MXFP8 cache achieves ~3.5x higher row capacity");
    check(rr.cache_bytes() > 0 && rr.cache_bytes() <= kBudget,
          "compact MXFP8 cache_bytes() strictly fits inside budget");

    // Build a bulk query (700 rows, 560 unique -> >= 512 so CpuPool multi-threaded emit_hits & scatter run!).
    std::vector<int64_t> query(700);
    for (size_t i = 0; i < 560; ++i) query[i] = int64_t(i);
    for (size_t i = 560; i < query.size(); ++i) {
        query[i] = (i % 7 == 0) ? -1 : int64_t((i * 13 + 3) % 560);
    }
    std::vector<float> ref_f32(query.size() * size_t(cols)), ref_bf16(query.size() * size_t(cols));
    ref_rr.gather_f32(query.data(), query.size(), ref_f32.data(), false);
    ref_rr.gather_f32(query.data(), query.size(), ref_bf16.data(), true);

    auto bitwise_eq = [&](const std::vector<float> & a, const std::vector<float> & b) {
        for (size_t i = 0; i < a.size(); ++i) {
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, &a[i], 4);
            std::memcpy(&ub, &b[i], 4);
            if (ua != ub) {
                if (std::isnan(a[i]) && std::isnan(b[i]) && ((ua >> 31) == (ub >> 31))) continue;
                return false;
            }
        }
        return true;
    };

    // 0) Direct compact miss-fetch + multi-threaded scatter (>=512 unique misses, NO prior prefetch_rows) + OOB pre-check.
    {
        Ds41RowReader miss_rr;
        miss_rr.open(g, "per_layer_token_embd.weight");
        miss_rr.set_cache_bytes(kBudget);
        f32_calls.store(0);
        raw_calls.store(0);
        raw_rows.store(0);
        std::vector<float> m_bf16(query.size() * size_t(cols)), m_small(16 * size_t(cols));
        miss_rr.gather_f32(query.data(), query.size(), m_bf16.data(), true);
        check(f32_calls.load() == 0 && raw_calls.load() == 1 && raw_rows.load() == 560,
              "direct compact miss-fetch uses gather_raw once for 560 unique rows");
        check(bitwise_eq(m_bf16, ref_bf16), "direct compact miss-fetch + parallel scatter matches uncached bit-for-bit");
        // Small (<512) hit fast-path on compact cache.
        miss_rr.gather_f32(query.data(), 16, m_small.data(), true);
        check(std::memcmp(m_small.data(), ref_bf16.data(), 16 * size_t(cols) * sizeof(float)) == 0,
              "small (<512) compact hit path matches bit-for-bit");
        // Out-of-bounds row throws BEFORE mutating cache_hits/cache_misses.
        const uint64_t h_before = miss_rr.cache_hits(), m_before = miss_rr.cache_misses();
        const int64_t bad_q[3] = {0, 1, nrows};
        bool threw = false;
        try {
            std::vector<float> tmp(3 * size_t(cols));
            miss_rr.gather_f32(bad_q, 3, tmp.data(), false);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw && miss_rr.cache_hits() == h_before && miss_rr.cache_misses() == m_before,
              "OOB cached gather throws without mutating cache stats");
    }

    // 1) Prefetch warms all 560 unique rows via gather_raw (0 FP32 gather calls); subsequent bulk gathers hit 100%
    //    and exercise CpuPool parallel emit_hits while holding cache_->mu.
    f32_calls.store(0);
    raw_calls.store(0);
    raw_rows.store(0);
    rr.prefetch_rows(query.data(), query.size());
    check(f32_calls.load() == 0 && raw_calls.load() == 1 && raw_rows.load() == 560,
          "prefetch_rows fetches unique rows via compact gather_raw only");

    std::vector<float> got_f32(query.size() * size_t(cols)), got_bf16(query.size() * size_t(cols));
    rr.gather_f32(query.data(), query.size(), got_f32.data(), false);
    rr.gather_f32(query.data(), query.size(), got_bf16.data(), true);
    check(f32_calls.load() == 0 && raw_calls.load() == 1 && rr.cache_misses() == 0 && rr.cache_hits() > 0,
          "post-prefetch bulk gathers achieve 100% cache hit rate with 0 extra disk reads");
    check(bitwise_eq(got_f32, ref_f32), "compact MXFP8 cache exact FP32 matches uncached bit-for-bit");
    check(bitwise_eq(got_bf16, ref_bf16), "compact MXFP8 cache fused BF16 matches uncached bit-for-bit (incl. subnormals)");

    // 2) Cancel check + 75% self-eviction cap + warm-cache anti-self-eviction + concurrent prefetch_rows & gather_f32.
    std::atomic<bool> cancel_now{true};
    std::vector<int64_t> cold_q;
    for (int r = 560; r < nrows; ++r) cold_q.push_back(r);
    const int calls_before_cancel = raw_calls.load();
    rr.prefetch_rows(cold_q.data(), cold_q.size(), &cancel_now);
    check(raw_calls.load() == calls_before_cancel, "prefetch_rows honors pre-set cancel flag");

    // Small compact cache (32 rows):
    // 2a) Cold prefetch of 80 unique rows with {5, 6} repeated 5x caps to 24 (75%) and prioritizes {5, 6}.
    Ds41RowReader small_rr;
    small_rr.open(g, "per_layer_token_embd.weight");
    small_rr.set_cache_bytes(32u * (raw_b + 13u) + 64u * 4u);
    check(small_rr.cache_capacity_rows() == 32, "small compact cache exact capacity");
    std::vector<int64_t> heavy;
    for (int r = 0; r < 80; ++r) heavy.push_back(r);
    for (int rep = 0; rep < 4; ++rep) { heavy.push_back(5); heavy.push_back(6); }
    raw_rows.store(0);
    small_rr.prefetch_rows(heavy.data(), heavy.size());
    check(raw_rows.load() == 24, "prefetch_rows caps single batch at 75% of cache capacity");
    const uint64_t misses_before = small_rr.cache_misses();
    const int64_t hot_pair[2] = {5, 6};
    std::vector<float> hot_out(2 * size_t(cols));
    small_rr.gather_f32(hot_pair, 2, hot_out.data(), true);
    check(small_rr.cache_misses() == misses_before, "capped prefetch_rows retains highest-frequency rows");

    // 2b) Warm-cache anti-self-eviction regression: saturate 24 slots to ref=3 (0..23), then prefetch a prompt
    //     containing 8 already-hot rows (0..7) + 24 new rows (100..123). All 8 batch hits AND all 24 newly
    //     prefetched rows must survive (0 self-evictions despite old slots 8..23 sitting at ref=3!).
    {
        Ds41RowReader warm_rr;
        warm_rr.open(g, "per_layer_token_embd.weight");
        warm_rr.set_cache_bytes(32u * (raw_b + 13u) + 64u * 4u);
        check(warm_rr.cache_capacity_rows() == 32, "warm anti-evict cache cap=32");
        std::vector<int64_t> seed24(24);
        for (int i = 0; i < 24; ++i) seed24[size_t(i)] = i;
        std::vector<float> tmp(24 * size_t(cols));
        for (int rep = 0; rep < 4; ++rep) warm_rr.gather_f32(seed24.data(), 24, tmp.data(), false);
        std::vector<int64_t> prompt32;
        for (int i = 0; i < 8; ++i) prompt32.push_back(i);
        for (int i = 0; i < 24; ++i) prompt32.push_back(100 + i);
        raw_rows.store(0);
        warm_rr.prefetch_rows(prompt32.data(), prompt32.size());
        check(raw_rows.load() == 24, "warm prefetch fetches all 24 missing rows (cap - batch_hits = 24)");
        const uint64_t m0 = warm_rr.cache_misses();
        std::vector<float> out32(32 * size_t(cols));
        warm_rr.gather_f32(prompt32.data(), prompt32.size(), out32.data(), false);
        check(warm_rr.cache_misses() == m0,
              "warm prefetch retains all 8 batch hits and all 24 prefetched rows with 0 self-evictions");
    }

    // 2c) Non-compact FP32 prefetch_rows parity.
    {
        GgufFile gf32;
        GgufTensor tf32;
        tf32.type = GGML_F32;
        tf32.ne = {uint64_t(cols), 64};
        tf32.gather = [&](const std::vector<uint64_t> & rows, float * dst) {
            for (size_t i = 0; i < rows.size(); ++i) decode_ref(rows[i], dst + i * size_t(cols));
        };
        gf32.tensors.emplace("f32.weight", std::move(tf32));
        Ds41RowReader f32_rr;
        f32_rr.open(gf32, "f32.weight");
        f32_rr.set_cache_bytes(64u * size_t(cols) * sizeof(float));
        std::vector<int64_t> q32(32);
        for (int i = 0; i < 32; ++i) q32[size_t(i)] = i;
        f32_rr.prefetch_rows(q32.data(), q32.size());
        std::vector<float> o32(32 * size_t(cols));
        f32_rr.gather_f32(q32.data(), q32.size(), o32.data(), true);
        check(f32_rr.cache_misses() == 0 &&
                  std::memcmp(o32.data(), ref_bf16.data(), 32 * size_t(cols) * sizeof(float)) == 0,
              "non-compact FP32 prefetch_rows populates cache cleanly");
    }

    // Concurrent prefetch_rows + bulk parallel gather_f32 across threads (TSan target).
    std::atomic<bool> conc_ok{true};
    std::thread tp([&] {
        for (int it = 0; it < 12; ++it) rr.prefetch_rows(cold_q.data(), cold_q.size());
    });
    std::thread tg([&] {
        std::vector<float> out(query.size() * size_t(cols));
        for (int it = 0; it < 12; ++it) {
            rr.gather_f32(query.data(), query.size(), out.data(), (it & 1) != 0);
            if (!bitwise_eq(out, (it & 1) ? ref_bf16 : ref_f32)) conc_ok.store(false, std::memory_order_relaxed);
        }
    });
    tp.join();
    tg.join();
    check(conc_ok.load(), "concurrent compact prefetch_rows + bulk gather_f32 exact and race-free");

    // 3) File-backed GGML_MXFP8_BLK (Unsloth GGUF layout) compact cache parity + cache_drops().
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto path = (tmp_dir / ("ds41_mxfp8_blk_test_" + std::to_string(os::process_id()) + ".bin")).string();
    const auto bf16_path = (tmp_dir / ("ds41_bf16_test_" + std::to_string(os::process_id()) + ".bin")).string();
    struct Cleanup {
        std::string p1, p2;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(p1, ec);
            std::filesystem::remove(p2, ec);
        }
    } cleanup{path, bf16_path};
    std::vector<uint8_t> blk_raw(size_t(nrows) * raw_b);
    for (int r = 0; r < nrows; ++r) {
        const uint8_t * src = table_raw.data() + size_t(r) * raw_b;
        uint8_t * dst = blk_raw.data() + size_t(r) * raw_b;
        for (int gr = 0; gr < cols / 32; ++gr) {
            dst[gr * 33] = src[cols + gr];
            std::memcpy(dst + gr * 33 + 1, src + gr * 32, 32);
        }
    }
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(blk_raw.data()), std::streamsize(blk_raw.size()));
    }
    GgufFile gf;
    gf.path = path;
    GgufTensor tf;
    tf.type = GGML_MXFP8_BLK;
    tf.ne = {uint64_t(cols), uint64_t(nrows)};
    tf.offset = 0;
    tf.bytes = blk_raw.size();
    gf.tensors.emplace("per_layer_token_embd.weight", std::move(tf));

    Ds41RowReader blk_rr;
    blk_rr.open(gf, "per_layer_token_embd.weight");
    blk_rr.set_cache_bytes(kBudget);
    blk_rr.set_drop_period_bytes(8u * 4096u);
    check(blk_rr.cache_capacity_rows() >= 760 && blk_rr.cache_bytes() <= kBudget,
          "file-backed GGML_MXFP8_BLK uses compact cache within budget");
    blk_rr.prefetch_rows(query.data(), query.size());
    std::vector<float> blk_f32(query.size() * size_t(cols)), blk_bf16(query.size() * size_t(cols));
    blk_rr.gather_f32(query.data(), query.size(), blk_f32.data(), false);
    blk_rr.gather_f32(query.data(), query.size(), blk_bf16.data(), true);
    check(blk_rr.cache_misses() == 0 && bitwise_eq(blk_f32, ref_f32) && bitwise_eq(blk_bf16, ref_bf16),
          "file-backed GGML_MXFP8_BLK compact cache + prefetch_rows bit-identical");
#if defined(__linux__)
    check(blk_rr.cache_drops() >= 1, "file-backed compact GGML_MXFP8_BLK triggers periodic cache_drops()");
#endif

    // 4) Generic dequantize_host_rows fallback in compact RowCache (file-backed GGML_BF16 table).
    {
        constexpr int b_cols = 64, b_rows = 64;
        std::vector<uint16_t> bf16_tbl(size_t(b_rows) * size_t(b_cols));
        for (int r = 0; r < b_rows; ++r) {
            for (int c = 0; c < b_cols; ++c) {
                const float v = float(r - 32) * 0.5f + float(c) * 0.0625f;
                uint32_t u = 0;
                std::memcpy(&u, &v, 4);
                bf16_tbl[size_t(r) * size_t(b_cols) + size_t(c)] = uint16_t(u >> 16);
            }
        }
        {
            std::ofstream out(bf16_path, std::ios::binary);
            out.write(reinterpret_cast<const char *>(bf16_tbl.data()),
                      std::streamsize(bf16_tbl.size() * sizeof(uint16_t)));
        }
        GgufFile gbf;
        gbf.path = bf16_path;
        GgufTensor tbf;
        tbf.type = GGML_BF16;
        tbf.ne = {uint64_t(b_cols), uint64_t(b_rows)};
        tbf.offset = 0;
        tbf.bytes = bf16_tbl.size() * sizeof(uint16_t);
        gbf.tensors.emplace("bf16.weight", std::move(tbf));

        Ds41RowReader bf_ref, bf_rr;
        bf_ref.open(gbf, "bf16.weight");
        bf_rr.open(gbf, "bf16.weight");
        bf_rr.set_cache_bytes(12u << 10);
        check(bf_rr.cache_capacity_rows() == size_t(b_rows) && bf_rr.cache_bytes() <= (12u << 10),
              "file-backed GGML_BF16 enables compact RowCache (~2x FP32 density)");
        std::vector<int64_t> bq = {0, 17, -1, 63, 17};
        std::vector<float> br(bq.size() * size_t(b_cols)), bg(bq.size() * size_t(b_cols));
        bf_ref.gather_f32(bq.data(), bq.size(), br.data(), true);
        bf_rr.prefetch_rows(bq.data(), bq.size());
        bf_rr.gather_f32(bq.data(), bq.size(), bg.data(), true);
        check(bf_rr.cache_misses() == 0 && bitwise_eq(bg, br),
              "compact RowCache generic dequantize_host_rows fallback (GGML_BF16) matches uncached bit-for-bit");
    }
}

void test_prefetch_pause_and_cancel() {
    // 5000 unique rows crosses kPauseChunkRows (4096) so before_chunk fires at least twice.
    constexpr int cols = 32;
    constexpr int nrows = 7000;
    constexpr int nquery = 5000;
    GgufFile g;
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {uint64_t(cols), uint64_t(nrows)};
    t.gather = [&](const std::vector<uint64_t> & rows, float * dst) {
        for (size_t i = 0; i < rows.size(); ++i) {
            const float base = float(rows[i]) * 0.25f;
            for (int c = 0; c < cols; ++c) dst[i * size_t(cols) + size_t(c)] = base + float(c);
        }
    };
    g.tensors.emplace("engram.pause", std::move(t));

    std::vector<int64_t> q(static_cast<size_t>(nquery));
    for (int i = 0; i < nquery; ++i) q[size_t(i)] = int64_t(nquery - 1 - i);

    // 1) Pause before chunk 1, then resume: completes with 0 misses on gather_f32.
    {
        Ds41RowReader rr;
        rr.open(g, "engram.pause");
        rr.set_cache_bytes(size_t(nrows) * size_t(cols) * sizeof(float));
        std::mutex mu;
        std::condition_variable cv;
        bool paused = false;
        int chunk_calls = 0;
        std::atomic<bool> cancel{false};
        std::thread th([&] {
            rr.prefetch_rows(q.data(), q.size(), &cancel, [&] {
                std::unique_lock<std::mutex> lk(mu);
                ++chunk_calls;
                if (chunk_calls == 2) {
                    paused = true;
                    cv.notify_all();
                    cv.wait(lk, [&] { return !paused || cancel.load(std::memory_order_acquire); });
                }
            });
        });
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return paused; });
            paused = false;
            cv.notify_all();
        }
        th.join();
        check(chunk_calls == 2, "before_chunk fired for both 4096-row chunks");
        std::vector<float> got(size_t(nquery) * size_t(cols));
        rr.gather_f32(q.data(), q.size(), got.data());
        check(rr.cache_misses() == 0 && rr.cache_hits() == uint64_t(nquery),
              "paused-and-resumed prefetch warms all 5000 rows with 0 misses");
    }

    // 2) Cancel while paused on chunk 1: exits cleanly without hanging or leaking pins.
    {
        Ds41RowReader rr;
        rr.open(g, "engram.pause");
        rr.set_cache_bytes(size_t(nrows) * size_t(cols) * sizeof(float));
        std::mutex mu;
        std::condition_variable cv;
        bool hit_pause = false;
        int chunk_calls = 0;
        std::atomic<bool> cancel{false};
        std::thread th([&] {
            rr.prefetch_rows(q.data(), q.size(), &cancel, [&] {
                std::unique_lock<std::mutex> lk(mu);
                ++chunk_calls;
                if (chunk_calls == 2) {
                    hit_pause = true;
                    cv.notify_all();
                    cv.wait(lk, [&] { return cancel.load(std::memory_order_acquire); });
                }
            });
        });
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return hit_pause; });
            cancel.store(true, std::memory_order_release);
            cv.notify_all();
        }
        th.join();
        // First 4096 rows were cached, remaining 904 were skipped on cancel.
        std::vector<float> got(size_t(nquery) * size_t(cols));
        rr.gather_f32(q.data(), q.size(), got.data());
        check(rr.cache_hits() == 4096u && rr.cache_misses() == uint64_t(nquery - 4096),
              "cancel while paused stops cleanly after chunk 0 with exact partial warm-up");
    }

    // 3) Compact MXFP8 branch: pause across 4096-row chunks, verify concurrent gather_f32 runs while
    //    paused (proving cache_->mu is unlocked during before_chunk), and verify cancel releases pins.
    {
        constexpr int mxfp8_cols = 256;
        constexpr size_t raw_rb = size_t(mxfp8_cols) + size_t(mxfp8_cols / 32);
        const auto row_val = [](uint64_t r, int c) -> uint8_t {
            const uint8_t mag = uint8_t(0x20u + ((r * 13u + uint64_t(c) * 7u) & 0x1fu));
            return ((r + uint64_t(c)) & 1u) ? uint8_t(0x80u | mag) : mag;
        };
        GgufFile gm;
        GgufTensor tm;
        tm.type = GGML_F32;
        tm.ne = {uint64_t(mxfp8_cols), uint64_t(nrows)};
        tm.gather = [&](const std::vector<uint64_t> & rows, float * dst) {
            std::fill_n(dst, rows.size() * size_t(mxfp8_cols), 0.0f);
        };
        tm.gather_raw_type = GGML_MXFP8;
        tm.gather_raw = [&](const std::vector<uint64_t> & rows, uint8_t * dst) {
            for (size_t i = 0; i < rows.size(); ++i) {
                uint8_t * row_dst = dst + i * raw_rb;
                for (int c = 0; c < mxfp8_cols; ++c) row_dst[c] = row_val(rows[i], c);
                for (int b = 0; b < mxfp8_cols / 32; ++b)
                    row_dst[mxfp8_cols + b] = uint8_t(125u + ((rows[i] + uint64_t(b)) & 3u));
            }
        };
        gm.tensors.emplace("engram.mxfp8.pause", std::move(tm));

        Ds41RowReader rr;
        rr.open(gm, "engram.mxfp8.pause");
        // Tight capacity (~5800 rows) so 4096 prefetched + 2000 unseen rows force eviction (proving unpin).
        rr.set_cache_bytes(size_t(6000) * (raw_rb + 32u));
        check(rr.cache_capacity_rows() >= 5500u && rr.cache_capacity_rows() < size_t(nrows),
              "compact MXFP8 pause test uses bounded compact RowCache");

        std::mutex mu;
        std::condition_variable cv;
        bool hit_pause = false;
        int chunk_calls = 0;
        std::atomic<bool> cancel{false};
        std::thread th([&] {
            rr.prefetch_rows(q.data(), q.size(), &cancel, [&] {
                std::unique_lock<std::mutex> lk(mu);
                ++chunk_calls;
                if (chunk_calls == 2) {
                    hit_pause = true;
                    cv.notify_all();
                    cv.wait(lk, [&] { return cancel.load(std::memory_order_acquire); });
                }
            });
        });
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return hit_pause; });
        }
        // Main thread calls gather_f32 while worker is paused inside before_chunk: must not deadlock.
        int64_t probe_rows[4] = {0, 1, 2, 3};
        std::vector<float> probe_out(4u * size_t(mxfp8_cols));
        rr.gather_f32(probe_rows, 4, probe_out.data());
        check(rr.cache_hits() == 4u && rr.cache_misses() == 0u,
              "concurrent gather_f32 hits chunk-0 compact rows while prefetch is paused");
        {
            std::unique_lock<std::mutex> lk(mu);
            cancel.store(true, std::memory_order_release);
            cv.notify_all();
        }
        th.join();
        check(chunk_calls == 2, "compact MXFP8 before_chunk fired across 4096-row boundary");

        // Evict past capacity with unseen rows [5000..6999] to verify cancel-while-paused released all pins.
        std::vector<int64_t> tail_rows(size_t(nrows - nquery));
        for (size_t i = 0; i < tail_rows.size(); ++i) tail_rows[i] = int64_t(nquery + int(i));
        std::vector<float> tail_out(tail_rows.size() * size_t(mxfp8_cols));
        rr.gather_f32(tail_rows.data(), tail_rows.size(), tail_out.data());
        std::vector<float> tail_check(tail_rows.size() * size_t(mxfp8_cols));
        rr.gather_f32(tail_rows.data(), tail_rows.size(), tail_check.data());
        check(std::memcmp(tail_out.data(), tail_check.data(), tail_out.size() * sizeof(float)) == 0,
              "compact MXFP8 post-cancel eviction succeeds cleanly with bit-exact re-read");
    }
}

}  // namespace

int main() {
    try {
        test_row_cache_exact_and_concurrent();
        test_gather_threads_and_file_page_drop();
        test_compact_mxfp8_cache_and_prefetch();
        test_prefetch_pause_and_cancel();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::puts("ds41_engram_cache: ok");
    return 0;
}
