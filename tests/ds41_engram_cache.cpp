// DeepSeek-V4.1 Engram exact FP32 CLOCK-frequency row cache unit tests (no CUDA).
#include "ds41_engram.hpp"
#include "gguf.hpp"

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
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

}  // namespace

int main() {
    try {
        test_row_cache_exact_and_concurrent();
        test_gather_threads_and_file_page_drop();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::puts("ds41_engram_cache: ok");
    return 0;
}
