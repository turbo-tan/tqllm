#include "device_caps.hpp"
#include "host_expert_tier.hpp"
#include "quant_kernels.cuh"
#include "tq3_expert_cache.hpp"
#include "udq_gpu_repack.cuh"
#include "x3_record.hpp"
#include "device_cap.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

using namespace tqllm;
static void check(cudaError_t rc) { if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }
static void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
template<class T> struct Device {
    T * p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    void put(const std::vector<T> & x) {
        check(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
        check(cudaStreamSynchronize(cudaStreamPerThread));  // the copy is on this stream, some kernels are on others
    }
    std::vector<T> get(size_t n) { std::vector<T> x(n); check(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return x; }
};
#include "expert_regrow_checks.hpp"
struct FaultingExpertLoader final : WeightFormat {
    std::unique_ptr<WeightFormat> base;
    const char * fail_on = nullptr;
    bool allow_row_split = true;
    mutable std::atomic<bool> injected{false};
    explicit FaultingExpertLoader(std::unique_ptr<WeightFormat> f) : base(std::move(f)) {}
    const char * name() const override { return base->name(); }
    Basis basis() const override { return base->basis(); }
    bool has_load_into() const override { return base->has_load_into(); }
    bool has_row_split_load_into() const override { return allow_row_split && base->has_row_split_load_into(); }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        return base->load(raw, rows, cols, up, s);
    }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols, void * data, size_t data_bytes,
                   void * aux, size_t aux_bytes, Mat & out) const override {
        if (raw == fail_on) {
            injected = true;
            throw std::runtime_error("injected lot repack failure");
        }
        return base->load_into(raw, raw_bytes, rows, cols, data, data_bytes, aux, aux_bytes, out);
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        base->matvec(m, x, y, n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override { base->dequant_h(m, out, s); }
};

static void run_loader_pipeline() {
    constexpr int hidden = 512, ff = 256, slots = 18, experts = 2 * slots, layers = 2;
    const std::array<std::array<uint32_t, 3>, layers> types{{{19, 19, 16}, {16, 16, 16}}};
    std::array<std::array<std::vector<char>, 3>, layers * experts> raw;
    std::mt19937 rng(541);
    for (int l = 0; l < layers; ++l) for (int e = 0; e < experts; ++e) for (int p = 0; p < 3; ++p) {
        uint64_t block, bytes;
        require(gguf_block_layout(types[l][p], block, bytes), "missing pipeline test layout");
        auto & data = raw[l * experts + e][p];
        data.resize(hidden * ff / block * bytes);
        for (auto & byte : data) byte = char(rng() & 255);
    }
    auto source = [&](int l, int id) {
        std::array<ExpertPayload, 3> payload;
        for (int p = 0; p < 3; ++p) {
            const auto & data = raw[l * experts + id][p];
            payload[p] = {types[l][p], {data.data(), data.size()}};
        }
        return payload;
    };
    std::vector<int> first, second;
    for (int i = 0; i < slots; ++i) { first.push_back(slots - 1 - i); second.push_back(slots + i); }

    cudaStream_t compute, misses;
    check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&misses, cudaStreamNonBlocking));
    std::array<std::vector<int>, 2> reference_slots;
    std::vector<char> reference_bytes;
    std::vector<char> reference_larger;
    // Keep the real repack implementation and reject one chosen raw slice when armed.
    FaultingExpertLoader * fault = nullptr;
    patch_weight_format(16, [&](std::unique_ptr<WeightFormat> base) {
        auto wrapper = std::make_unique<FaultingExpertLoader>(std::move(base));
        fault = wrapper.get();
        return wrapper;
    });
    for (bool pipeline : {false, true}) {
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(32) << 20, source, compute);
        const auto upload_stream = cache.set_miss_stream(misses);
        cache.set_loader_miss_pipeline(pipeline);
        const auto initial_slots = cache.prepare(0, first);
        cache.wait_misses();
        const auto layout = cache.bank_layout(0);
        size_t bank_bytes = 0;
        for (size_t piece : layout.piece) bank_bytes += piece * slots;
        char * readback = nullptr;
        check(cudaMallocHost(reinterpret_cast<void **>(&readback), 2 * bank_bytes));
        auto read_bank = [&](const MixedExpertCache::BankLayout & bank, char * out) {
            for (int p = 0; p < 6; ++p) if (const size_t bytes = bank.piece[p] * slots) {
                check(cudaMemcpyAsync(out, bank.dst[p], bytes, cudaMemcpyDeviceToHost, compute));
                out += bytes;
            }
        };
        // Keep the old bank busy so the first replacement lot is still queued when repack reaches the third lot.
        check(cudaLaunchHostFunc(compute, [](void *) { std::this_thread::sleep_for(std::chrono::milliseconds(75)); }, nullptr));
        read_bank(layout, readback);
        const auto replacement_slots = cache.prepare(0, second);
        cache.wait_misses();
        read_bank(layout, readback + bank_bytes);
        check(cudaStreamSynchronize(compute));  // only the compute stream, via wait_misses()
        const std::vector<char> bytes(readback, readback + 2 * bank_bytes);
        check(cudaFreeHost(readback));
        if (!pipeline) {
            reference_slots = {initial_slots, replacement_slots};
            reference_bytes = bytes;
        } else {
            require(initial_slots == reference_slots[0] && replacement_slots == reference_slots[1],
                    "pipelined loader changed bank slot assignment");
            require(bytes == reference_bytes, "pipelined loader changed bytes or overwrote a bank before release");
        }
        cache.prepare_for_compute(1, first);  // wider slot: both halves must grow
        const auto larger = cache.bank_layout(1);
        size_t larger_bytes = 0;
        for (size_t piece : larger.piece) larger_bytes += piece * slots;
        require(larger_bytes > bank_bytes, "pipeline fixture did not grow the two staging halves");
        check(cudaMallocHost(reinterpret_cast<void **>(&readback), larger_bytes));
        read_bank(larger, readback);
        check(cudaStreamSynchronize(compute));
        if (pipeline) {
            require(std::equal(reference_larger.begin(), reference_larger.end(), readback), "larger staged bank differs");
        } else {
            reference_larger.assign(readback, readback + larger_bytes);
        }
        check(cudaFreeHost(readback));

        require(cache.stats().loader_miss_lots == (pipeline ? 9 : 0), "opt-in did not submit three lots per fill");
        if (!pipeline) continue;

        // Make layer 0 active so its release is queued behind the callback below.
        cache.prepare_for_compute(0, second);
        fault->fail_on = raw[8][2].data();  // sorted miss #9 (second lot)
        check(cudaLaunchHostFunc(compute, [](void * opaque) {
            const auto & injected = static_cast<FaultingExpertLoader *>(opaque)->injected;
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!injected && std::chrono::steady_clock::now() < limit)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(75));
        }, fault));
        bool threw = false;
        try { cache.prepare(0, first); }
        catch (const std::runtime_error & e) { threw = std::string(e.what()) == "injected lot repack failure"; }
        fault->fail_on = nullptr;
        require(threw && fault->injected && cache.stats().loader_miss_lots == 10, "did not fail after submitting one lot");
        require(cudaStreamQuery(upload_stream) == cudaSuccess, "failed prepare returned before draining the submitted copies");
        for (int id : first) require(!cache.resident(0, id), "failed lot left a new expert resident");
        const auto after_failure = cache.bank_state(0);
        require(std::count(after_failure.ids.begin(), after_failure.ids.end(), -1) == 8,
                "failed prepare did not roll back precisely the submitted slots");
        for (int id : after_failure.ids)
            require(id == -1 || (id >= slots && cache.resident(0, id)), "failed prepare damaged unaffected residency");
        const auto retried = cache.prepare_for_compute(0, first);
        require(cache.stats().loader_miss_lots == 10, "retry did not use the serial loader");
        check(cudaMallocHost(reinterpret_cast<void **>(&readback), bank_bytes));
        read_bank(layout, readback);
        check(cudaStreamSynchronize(compute));
        size_t offset = 0;
        for (size_t piece : layout.piece) if (piece) {
            for (int i = 0; i < slots; ++i)
                require(std::memcmp(readback + offset + retried[i] * piece,
                                    reference_bytes.data() + offset + reference_slots[0][i] * piece, piece) == 0,
                        "serial retry returned different expert bytes");
            offset += piece * slots;
        }
        check(cudaFreeHost(readback));

        // Two lots need no staging reuse once DMA is queued. Hold the miss stream so even a fast
        // GPU cannot complete the final copy before the compute fence is tested.
        cache.set_loader_miss_pipeline(true);
        std::atomic<bool> allow_upload{false};
        cudaEvent_t compute_done;
        check(cudaEventCreateWithFlags(&compute_done, cudaEventDisableTiming));
        check(cudaLaunchHostFunc(upload_stream, [](void * opaque) {
            const auto & allowed = *static_cast<std::atomic<bool> *>(opaque);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!allowed && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }, &allow_upload));
        cudaError_t before_upload;
        try {
            cache.prepare_for_compute(0, {second.begin(), second.begin() + 16});
            check(cudaEventRecord(compute_done, compute));
            const auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
            do {
                before_upload = cudaEventQuery(compute_done);
                if (before_upload != cudaErrorNotReady) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            } while (std::chrono::steady_clock::now() < limit);
        } catch (...) {
            allow_upload = true;
            cudaStreamSynchronize(upload_stream);
            cudaEventDestroy(compute_done);
            throw;
        }
        allow_upload = true;
        check(cudaEventSynchronize(compute_done));
        check(cudaStreamSynchronize(upload_stream));
        check(cudaEventDestroy(compute_done));
        require(before_upload == cudaErrorNotReady, "compute passed wait_misses() while uploads were blocked");
        require(cache.stats().loader_miss_lots == 12, "final wait did not cover two pipelined lots");
    }
    patch_weight_format(16, [](std::unique_ptr<WeightFormat> f) {
        return std::move(static_cast<FaultingExpertLoader *>(f.get())->base);
    });
    check(cudaStreamDestroy(misses));
    check(cudaStreamDestroy(compute));
    std::puts("loader pipeline: bitwise bank parity, staging growth, compute wait and failed-lot rollback/retry PASS");
}

static void run_small_miss_early_dma() {
    constexpr int hidden = 512, ff = 256, slots = 10, experts = 24, layers = 2;
    const std::array<std::array<uint32_t, 3>, layers> types{{{19, 19, 16}, {16, 16, 16}}};
    std::array<std::array<std::vector<char>, 3>, layers * experts> raw;
    std::mt19937 rng(917);
    for (int l = 0; l < layers; ++l) for (int e = 0; e < experts; ++e) for (int p = 0; p < 3; ++p) {
        uint64_t block, bytes;
        require(gguf_block_layout(types[l][p], block, bytes), "missing small-miss test layout");
        auto & data = raw[l * experts + e][p];
        data.resize(hidden * ff / block * bytes);
        for (auto & byte : data) byte = char(rng() & 255);
    }
    auto source = [&](int l, int id) {
        std::array<ExpertPayload, 3> payload;
        for (int p = 0; p < 3; ++p) {
            const auto & data = raw[l * experts + id][p];
            payload[p] = {types[l][p], {data.data(), data.size()}};
        }
        return payload;
    };
    cudaStream_t compute, misses;
    check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&misses, cudaStreamNonBlocking));
    FaultingExpertLoader * fault = nullptr;
    patch_weight_format(16, [&](std::unique_ptr<WeightFormat> base) {
        auto wrapper = std::make_unique<FaultingExpertLoader>(std::move(base));
        fault = wrapper.get();
        return wrapper;
    });
    auto read_bank_async = [&](const MixedExpertCache::BankLayout & bank, char * out) {
        for (int p = 0; p < 6; ++p) if (const size_t bytes = bank.piece[p] * slots) {
            check(cudaMemcpyAsync(out, bank.dst[p], bytes, cudaMemcpyDeviceToHost, compute));
            out += bytes;
        }
    };
    auto read_bank = [&](const MixedExpertCache::BankLayout & bank) {
        size_t total = 0;
        for (size_t piece : bank.piece) total += piece * slots;
        std::vector<char> out(total, 0);
        read_bank_async(bank, out.data());
        check(cudaStreamSynchronize(compute));
        return out;
    };
    // Compare serial (!pipeline), early DMA with row-split half-first, and early DMA without row-split across n=1..8.
    std::vector<std::vector<int>> saved_reqs;
    std::vector<std::vector<int>> ref_slots;
    std::vector<std::vector<char>> ref_banks;
    std::vector<uint64_t> ref_bytes;
    for (int mode = 0; mode < 3; ++mode) {
        const bool pipeline = mode > 0;
        fault->allow_row_split = mode != 2;
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(32) << 20, source, compute);
        cache.set_miss_stream(misses);
        cache.set_loader_miss_pipeline(pipeline);
        size_t step = 0;
        for (int l = 0; l < layers; ++l) {
            const std::vector<int> seed{0, 1, 2, 3, 4, 5, 6, 7};
            const uint64_t seed_lots_before = cache.stats().loader_miss_lots;
            cache.prepare_for_compute(l, seed);
            const uint64_t want_seed_lots = pipeline ? uint64_t(8 + (fault->allow_row_split ? 1 : 0)) : 0;
            require(cache.stats().loader_miss_lots - seed_lots_before == want_seed_lots, "unexpected seed early-DMA lot count");
            const auto layout = cache.bank_layout(l);
            size_t bank_sz = 0;
            for (size_t piece : layout.piece) bank_sz += piece * slots;
            char * readback = nullptr;
            check(cudaMallocHost(reinterpret_cast<void **>(&readback), 2 * bank_sz));
            for (int n = 1; n <= 8; ++n) {
                cache.prepare_for_compute(l, seed);
                std::vector<int> req;
                if (mode == 0) {
                    if (n <= 6) req.push_back(0);
                    for (int cand = 8; cand < experts && int(req.size()) < n + (n <= 6 ? 1 : 0); ++cand) {
                        if (!cache.resident(l, cand)) req.push_back(cand);
                    }
                    saved_reqs.push_back(req);
                } else {
                    req = saved_reqs[step];
                }
                const uint64_t lots_before = cache.stats().loader_miss_lots;
                const uint64_t m_before = cache.stats().misses;
                const uint64_t b_before = cache.stats().transfer_bytes;
                // Keep the old bank busy on compute so early DMA must wait for bank->released before writing.
                check(cudaLaunchHostFunc(compute, [](void *) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }, nullptr));
                read_bank_async(layout, readback);
                const auto got_slots = cache.prepare(l, req);
                cache.wait_misses();
                read_bank_async(layout, readback + bank_sz);
                check(cudaStreamSynchronize(compute));
                const uint64_t got_misses = cache.stats().misses - m_before;
                require(got_misses == uint64_t(n), "small-miss test did not produce exact n misses");
                const uint64_t got_lots = cache.stats().loader_miss_lots - lots_before;
                const uint64_t want_lots = pipeline ? uint64_t(n + (fault->allow_row_split ? 1 : 0)) : 0;
                require(got_lots == want_lots, "small-miss early DMA submitted unexpected lot count");
                const std::vector<char> snapshot(readback, readback + 2 * bank_sz);
                const uint64_t got_xfer = cache.stats().transfer_bytes - b_before;
                if (mode == 0) {
                    ref_slots.push_back(got_slots);
                    ref_banks.push_back(snapshot);
                    ref_bytes.push_back(got_xfer);
                } else {
                    require(got_slots == ref_slots[step], "small-miss early DMA changed slot assignment");
                    require(snapshot == ref_banks[step], "small-miss early DMA changed bytes or overwrote bank before release");
                    require(got_xfer == ref_bytes[step], "small-miss early DMA changed transfer bytes");
                }
                ++step;
            }
            check(cudaFreeHost(readback));
        }
    }
    fault->allow_row_split = true;

    // Fault injection: (1) second half of n=1 fails after first half DMA was submitted;
    // (2) third miss of n=3 fails after miss 0 (2 halves) and miss 1 (full) DMAs were submitted.
    for (int fault_case = 0; fault_case < 2; ++fault_case) {
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(32) << 20, source, compute);
        const auto upload_stream = cache.set_miss_stream(misses);
        cache.set_loader_miss_pipeline(true);
        std::vector<int> initial{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        cache.prepare_for_compute(0, initial);
        const uint64_t lots0 = cache.stats().loader_miss_lots;
        const std::vector<int> req = fault_case == 0 ? std::vector<int>{10} : std::vector<int>{10, 11, 12};
        const auto & target_raw = raw[fault_case == 0 ? 10 : 12][2];
        fault->injected = false;
        fault->fail_on = target_raw.data() + (fault_case == 0 ? target_raw.size() / 2 : 0);
        check(cudaLaunchHostFunc(compute, [](void * opaque) {
            const auto & injected = static_cast<FaultingExpertLoader *>(opaque)->injected;
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!injected && std::chrono::steady_clock::now() < limit)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }, fault));
        bool threw = false;
        try { cache.prepare(0, req); }
        catch (const std::runtime_error & e) { threw = std::string(e.what()) == "injected lot repack failure"; }
        fault->fail_on = nullptr;
        const uint64_t expected_partial_lots = fault_case == 0 ? 1 : 3;
        require(threw && fault->injected && cache.stats().loader_miss_lots == lots0 + expected_partial_lots,
                "small-miss fault did not fail after expected early DMA lots");
        require(cudaStreamQuery(upload_stream) == cudaSuccess, "failed small-miss prepare returned before draining upload stream");
        for (int id : req) require(!cache.resident(0, id), "failed small-miss left partial expert resident");
        const auto st = cache.bank_state(0);
        const int expected_empty = fault_case == 0 ? 1 : 2;
        require(std::count(st.ids.begin(), st.ids.end(), -1) == expected_empty,
                "failed small-miss did not roll back exact submitted slots");
        for (int id : st.ids) require(id == -1 || (id < 10 && cache.resident(0, id)), "failed small-miss damaged unaffected residents");
        // Retry must stay on sticky serial fallback and reproduce exact bytes.
        cache.prepare_for_compute(0, req);
        require(cache.stats().loader_miss_lots == lots0 + expected_partial_lots, "small-miss retry did not stay serial");
        const auto retried_bank = read_bank(cache.bank_layout(0));
        MixedExpertCache oracle(layers, experts, hidden, ff, slots, size_t(32) << 20, source, compute);
        oracle.set_miss_stream(misses);
        oracle.prepare_for_compute(0, initial);
        oracle.prepare_for_compute(0, req);
        const auto oracle_bank = read_bank(oracle.bank_layout(0));
        // Compare every requested expert's slot bytes against serial oracle.
        const auto lay = cache.bank_layout(0);
        const auto olay = oracle.bank_layout(0);
        for (int id : req) {
            const auto cs = cache.bank_state(0).ids;
            const auto os = oracle.bank_state(0).ids;
            const int ci = int(std::find(cs.begin(), cs.end(), id) - cs.begin());
            const int oi = int(std::find(os.begin(), os.end(), id) - os.begin());
            size_t off = 0;
            for (size_t piece : lay.piece) if (piece) {
                require(std::memcmp(retried_bank.data() + off + size_t(ci) * piece,
                                    oracle_bank.data() + off + size_t(oi) * piece, piece) == 0,
                        "small-miss serial retry produced different expert bytes");
                off += piece * slots;
            }
            (void) olay;
        }
    }

    // Compute fence test: wait_misses() must block compute until early DMA (n=1 half and n=3 each) finishes.
    for (int n : {1, 3}) {
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(32) << 20, source, compute);
        const auto upload_stream = cache.set_miss_stream(misses);
        cache.set_loader_miss_pipeline(true);
        cache.prepare_for_compute(0, {0, 1, 2, 3});
        cache.prepare_for_compute(0, {4, 5, 6, 7});  // warm both pinned staging halves, leaving 10..12 cold
        std::atomic<bool> allow_upload{false};
        cudaEvent_t compute_done;
        check(cudaEventCreateWithFlags(&compute_done, cudaEventDisableTiming));
        check(cudaLaunchHostFunc(upload_stream, [](void * opaque) {
            const auto & allowed = *static_cast<std::atomic<bool> *>(opaque);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!allowed && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }, &allow_upload));
        cudaError_t before_upload;
        std::vector<int> req;
        for (int i = 0; i < n; ++i) req.push_back(10 + i);
        try {
            cache.prepare_for_compute(0, req);
            check(cudaEventRecord(compute_done, compute));
            const auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(80);
            do {
                before_upload = cudaEventQuery(compute_done);
                if (before_upload != cudaErrorNotReady) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            } while (std::chrono::steady_clock::now() < limit);
        } catch (...) {
            allow_upload = true;
            cudaStreamSynchronize(upload_stream);
            cudaEventDestroy(compute_done);
            throw;
        }
        allow_upload = true;
        check(cudaEventSynchronize(compute_done));
        check(cudaStreamSynchronize(upload_stream));
        check(cudaEventDestroy(compute_done));
        require(before_upload == cudaErrorNotReady, "compute passed wait_misses() while small-miss early DMA was blocked");
    }

    patch_weight_format(16, [](std::unique_ptr<WeightFormat> f) {
        return std::move(static_cast<FaultingExpertLoader *>(f.get())->base);
    });
    check(cudaStreamDestroy(misses));
    check(cudaStreamDestroy(compute));
    std::puts("small-miss early DMA: half+each bitwise parity, fallback, compute fence and fault rollback PASS");
}

static void run_gpu_repack_pipeline() {
    constexpr int hidden = 512, ff = 256, slots = 18, experts = 2 * slots, layers = 3;
    const std::array<std::array<uint32_t, 3>, layers> types{{{19, 19, 19}, {19, 19, 16}, {16, 16, 16}}};
    std::array<std::array<std::vector<char>, 3>, layers * experts> raw;
    std::array<size_t, layers> raw_expert_bytes{};
    std::mt19937 rng(1337);
    for (int l = 0; l < layers; ++l) {
        size_t sum = 0;
        for (int p = 0; p < 3; ++p) {
            uint64_t block, bytes;
            require(gguf_block_layout(types[l][p], block, bytes), "missing gpu-repack test layout");
            sum += size_t(hidden) * size_t(ff) / size_t(block) * size_t(bytes);
        }
        raw_expert_bytes[l] = sum;
        for (int e = 0; e < experts; ++e) for (int p = 0; p < 3; ++p) {
            uint64_t block, bytes;
            require(gguf_block_layout(types[l][p], block, bytes), "missing gpu-repack test layout");
            auto & data = raw[l * experts + e][p];
            data.resize(size_t(hidden) * size_t(ff) / size_t(block) * size_t(bytes));
            for (auto & byte : data) byte = char(rng() & 255);
        }
    }
    auto source = [&](int l, int id) {
        std::array<ExpertPayload, 3> payload;
        for (int p = 0; p < 3; ++p) {
            const auto & data = raw[l * experts + id][p];
            payload[p] = {types[l][p], {data.data(), data.size()}};
        }
        return payload;
    };
    std::vector<int> first, second;
    for (int i = 0; i < slots; ++i) { first.push_back(slots - 1 - i); second.push_back(slots + i); }

    cudaStream_t compute, misses;
    check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&misses, cudaStreamNonBlocking));
    auto read_bank_async = [&](const MixedExpertCache::BankLayout & bank, char * out) {
        for (int p = 0; p < 6; ++p) if (const size_t bytes = bank.piece[p] * slots) {
            check(cudaMemcpyAsync(out, bank.dst[p], bytes, cudaMemcpyDeviceToHost, compute));
            out += bytes;
        }
    };

    std::array<std::vector<int>, layers> ref_init, ref_repl, ref_mix;
    std::array<std::vector<char>, layers> ref_bytes, ref_mix_bytes;
    for (bool pipeline : {false, true}) {
        MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(64) << 20, source, compute);
        cache.set_miss_stream(misses);
        cache.set_loader_miss_pipeline(pipeline);
        for (int l = 0; l < layers; ++l) {
            const auto init_slots = cache.prepare(l, first);
            cache.wait_misses();
            const auto layout = cache.bank_layout(l);
            size_t bank_bytes = 0;
            for (size_t piece : layout.piece) bank_bytes += piece * slots;
            const size_t packed_expert_bytes = bank_bytes / size_t(slots);
            require(raw_expert_bytes[l] < packed_expert_bytes, "expected raw GGUF bytes smaller than repacked");

            char * readback = nullptr;
            check(cudaMallocHost(reinterpret_cast<void **>(&readback), 2 * bank_bytes));
            const uint64_t lots0 = cache.stats().loader_miss_lots;
            const uint64_t xfer0 = cache.stats().transfer_bytes;
            // Keep old bank busy on compute so GPU split must wait for bank->released before overwriting slots.
            check(cudaLaunchHostFunc(compute, [](void *) { std::this_thread::sleep_for(std::chrono::milliseconds(40)); }, nullptr));
            read_bank_async(layout, readback);
            const auto repl_slots = cache.prepare(l, second);
            cache.wait_misses();
            read_bank_async(layout, readback + bank_bytes);
            check(cudaStreamSynchronize(compute));
            const uint64_t xfer_repl = cache.stats().transfer_bytes - xfer0;
            const uint64_t lots_repl = cache.stats().loader_miss_lots - lots0;
            const std::vector<char> bytes(readback, readback + 2 * bank_bytes);
            check(cudaFreeHost(readback));

            if (!pipeline) {
                ref_init[l] = init_slots;
                ref_repl[l] = repl_slots;
                ref_bytes[l] = bytes;
                require(xfer_repl == uint64_t(slots) * packed_expert_bytes,
                        "serial path unexpected transfer bytes");
            } else {
                require(init_slots == ref_init[l] && repl_slots == ref_repl[l],
                        "gpu repack changed slot assignments");
                require(bytes == ref_bytes[l],
                        "gpu repack changed bank bytes or overwrote bank before release");
                require(xfer_repl == uint64_t(slots) * raw_expert_bytes[l],
                        "gpu repack did not transfer exact raw GGUF byte count");
                require(lots_repl == uint64_t(slots),
                        "gpu repack unexpected loader_miss_lots count");
            }

            // Mixed small-miss (n=2 -> early DMA) -> gpu repack (n=5) -> small-miss (n=1) -> gpu repack (n=7)
            // including back-to-back prepares without intermediate wait_misses.
            const uint64_t x1 = cache.stats().transfer_bytes;
            cache.prepare(l, {0, 1});              // 2 misses (early DMA)
            const uint64_t x2 = cache.stats().transfer_bytes;
            cache.prepare(l, {2, 3, 4, 5, 6});     // 5 misses (gpu repack)
            const uint64_t x3 = cache.stats().transfer_bytes;
            cache.prepare(l, {7});                 // 1 miss (early DMA)
            const uint64_t x4 = cache.stats().transfer_bytes;
            const auto mix_slots = cache.prepare(l, {8, 9, 10, 11, 12, 13, 14});  // 7 misses (gpu repack)
            const uint64_t x5 = cache.stats().transfer_bytes;
            cache.wait_misses();

            std::vector<char> mix_bytes(bank_bytes, 0);
            read_bank_async(layout, mix_bytes.data());
            check(cudaStreamSynchronize(compute));
            if (!pipeline) {
                ref_mix[l] = mix_slots;
                ref_mix_bytes[l] = mix_bytes;
            } else {
                require(mix_slots == ref_mix[l], "mixed gpu-repack/early-dma changed slot assignments");
                require(mix_bytes == ref_mix_bytes[l], "mixed gpu-repack/early-dma bank bytes differ");
                require(x2 - x1 == 2 * packed_expert_bytes, "n=2 should stay on early-dma packed transfer");
                require(x3 - x2 == 5 * raw_expert_bytes[l], "n=5 should use gpu-repack raw transfer");
                require(x4 - x3 == 1 * packed_expert_bytes, "n=1 should stay on early-dma packed transfer");
                require(x5 - x4 == 7 * raw_expert_bytes[l], "n=7 should use gpu-repack raw transfer");
            }
        }
        cache.set_miss_stream(nullptr);
        cache.set_miss_stream(misses);
        cache.clear();
        cache.prepare_for_compute(0, {0, 1, 2, 3, 4});
    }
    check(cudaStreamDestroy(misses));
    check(cudaStreamDestroy(compute));

    // Direct kernel unit tests: coalesced 128-block uint4 path, <128 tails, 2-byte and 1-byte unaligned fallbacks,
    // guard bytes, 0-block plane and invalid argument rejection.
    {
        cudaStream_t st = nullptr;
        check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        const std::array<std::array<int, 3>, 3> configs{{{1, 1, 1}, {1, 1, 2}, {2, 2, 2}}};
        const std::vector<int> block_counts{1, 7, 127, 128, 129, 255, 257};
        const std::vector<size_t> misaligns{0, 2, 1};
        constexpr size_t kGuard = 64;
        for (const auto & kinds : configs) {
            for (int nb : block_counts) {
                for (size_t shift : misaligns) {
                    if (shift != 0 && nb != 7 && nb != 128 && nb != 129) continue;
                    std::array<std::vector<char>, 3> h_raw, ref_data, ref_aux;
                    std::array<std::unique_ptr<Device<char>>, 3> d_raw, d_data, d_aux;
                    tqllm_cuda::UdqSplitJob job{};
                    for (int p = 0; p < 3; ++p) {
                        const bool iq1 = (kinds[p] == tqllm_cuda::kUdqGpuRepackIq1S);
                        const uint32_t gtype = iq1 ? 19u : 16u;
                        const size_t rb = iq1 ? 50u : 66u;
                        const size_t db = iq1 ? 32u : 64u;
                        const size_t ab = iq1 ? 20u : 4u;
                        const int plane_nb = (p == 2 && nb == 129 && shift == 0) ? 0 : nb;
                        if (plane_nb == 0) {
                            job.plane[p] = {nullptr, nullptr, nullptr, 0, kinds[p]};
                            continue;
                        }
                        h_raw[p].resize(size_t(plane_nb) * rb);
                        for (size_t i = 0; i < h_raw[p].size(); ++i)
                            h_raw[p][i] = char((i * 53 + size_t(p) * 19 + size_t(plane_nb) * 7 + shift) & 0xff);
                        ref_data[p].assign(size_t(plane_nb) * db, 0x5a);
                        ref_aux[p].assign(size_t(plane_nb) * ab, 0x5a);
                        Mat out{};
                        require(weight_format(gtype)->load_into(h_raw[p].data(), h_raw[p].size(), plane_nb, 256,
                                                                ref_data[p].data(), ref_data[p].size(),
                                                                ref_aux[p].data(), ref_aux[p].size(), out),
                                "load_into failed in udq_gpu_split unit test");

                        std::vector<char> padded_raw(kGuard + shift + h_raw[p].size() + kGuard, char(0xa5));
                        std::memcpy(padded_raw.data() + kGuard + shift, h_raw[p].data(), h_raw[p].size());
                        std::vector<char> padded_data(kGuard + shift + ref_data[p].size() + kGuard, char(0xa5));
                        std::vector<char> padded_aux(kGuard + shift + ref_aux[p].size() + kGuard, char(0xa5));

                        d_raw[p] = std::make_unique<Device<char>>(padded_raw.size());
                        d_data[p] = std::make_unique<Device<char>>(padded_data.size());
                        d_aux[p] = std::make_unique<Device<char>>(padded_aux.size());
                        d_raw[p]->put(padded_raw);
                        d_data[p]->put(padded_data);
                        d_aux[p]->put(padded_aux);
                        job.plane[p] = {
                            d_raw[p]->p + kGuard + shift,
                            d_data[p]->p + kGuard + shift,
                            d_aux[p]->p + kGuard + shift,
                            plane_nb,
                            kinds[p],
                        };
                    }
                    check(tqllm_cuda::udq_gpu_split(job, st));
                    check(cudaStreamSynchronize(st));
                    for (int p = 0; p < 3; ++p) {
                        if (job.plane[p].blocks == 0) continue;
                        const size_t db = ref_data[p].size(), ab = ref_aux[p].size();
                        const auto got_data = d_data[p]->get(kGuard + shift + db + kGuard);
                        const auto got_aux = d_aux[p]->get(kGuard + shift + ab + kGuard);
                        require(std::memcmp(got_data.data() + kGuard + shift, ref_data[p].data(), db) == 0,
                                "udq_gpu_split data plane mismatch");
                        require(std::memcmp(got_aux.data() + kGuard + shift, ref_aux[p].data(), ab) == 0,
                                "udq_gpu_split aux plane mismatch");
                        for (size_t i = 0; i < kGuard + shift; ++i)
                            require(got_data[i] == char(0xa5) && got_aux[i] == char(0xa5), "udq_gpu_split overwrote leading guard");
                        for (size_t i = 0; i < kGuard; ++i)
                            require(got_data[kGuard + shift + db + i] == char(0xa5) &&
                                    got_aux[kGuard + shift + ab + i] == char(0xa5),
                                    "udq_gpu_split overwrote trailing guard");
                    }
                }
            }
        }
        tqllm_cuda::UdqSplitJob bad{};
        bad.plane[0].blocks = -1;
        require(tqllm_cuda::udq_gpu_split(bad, st) == cudaErrorInvalidValue, "negative blocks accepted");
        bad.plane[0] = {nullptr, nullptr, nullptr, 4, tqllm_cuda::kUdqGpuRepackIq1S};
        require(tqllm_cuda::udq_gpu_split(bad, st) == cudaErrorInvalidValue, "null pointer accepted");
        char dummy = 0;
        bad.plane[0] = {&dummy, &dummy, &dummy, 4, tqllm_cuda::kUdqGpuRepackNone};
        require(tqllm_cuda::udq_gpu_split(bad, st) == cudaErrorInvalidValue, "invalid kind accepted");
        bad.plane[0] = {&dummy, &dummy, &dummy, 32, tqllm_cuda::kUdqGpuRepackIq1S, 0, true};
        require(tqllm_cuda::udq_gpu_split(bad, st) == cudaErrorInvalidValue, "tiled sbr=0 accepted");
        bad.plane[0] = {&dummy, &dummy, &dummy, 30, tqllm_cuda::kUdqGpuRepackIq1S, 2, true};
        require(tqllm_cuda::udq_gpu_split(bad, st) == cudaErrorInvalidValue, "tiled non-16-row blocks accepted");
        tqllm_cuda::UdqSplitJob empty{};
        require(tqllm_cuda::udq_gpu_split(empty, st) == cudaSuccess, "empty job rejected");

        // Tiled GPU repack byte-for-byte parity vs tile_expert_rows(untiled) across IQ1_S and IQ2_XXS
        // (covers 128-superblock coalesced path, <128 scalar tail, and misaligned fallback).
        for (const auto & kinds : configs) {
            for (auto [rows_t, cols_t] : std::vector<std::pair<int, int>>{{16, 256}, {48, 512}, {64, 512}}) {
                const int sbr = cols_t / 256;
                const int plane_nb = rows_t * sbr;
                for (size_t shift : {size_t(0), size_t(2)}) {
                    if (shift && rows_t != 48) continue;
                    std::array<std::vector<char>, 3> h_raw, ref_data, ref_tiled, ref_aux;
                    std::array<std::unique_ptr<Device<char>>, 3> d_raw, d_data, d_aux;
                    tqllm_cuda::UdqSplitJob job{};
                    for (int p = 0; p < 3; ++p) {
                        const bool iq1 = (kinds[p] == tqllm_cuda::kUdqGpuRepackIq1S);
                        const uint32_t gtype = iq1 ? 19u : 16u;
                        const size_t rb = iq1 ? 50u : 66u, db = iq1 ? 32u : 64u, ab = iq1 ? 20u : 4u;
                        const int bpb = iq1 ? 4 : 8;
                        h_raw[p].resize(size_t(plane_nb) * rb);
                        for (size_t i = 0; i < h_raw[p].size(); ++i)
                            h_raw[p][i] = char((i * 41 + size_t(p) * 13 + size_t(rows_t) * 7 + shift) & 0xff);
                        ref_data[p].assign(size_t(plane_nb) * db, 0);
                        ref_tiled[p].assign(size_t(plane_nb) * db, 0);
                        ref_aux[p].assign(size_t(plane_nb) * ab, 0);
                        Mat out{};
                        require(weight_format(gtype)->load_into(h_raw[p].data(), h_raw[p].size(), rows_t, cols_t,
                                                                ref_data[p].data(), ref_data[p].size(),
                                                                ref_aux[p].data(), ref_aux[p].size(), out),
                                "load_into failed in tiled udq_gpu_split unit test");
                        tqllm_cuda::tile_expert_rows(ref_data[p].data(), ref_tiled[p].data(), rows_t, cols_t, bpb);
                        std::vector<char> padded_raw(kGuard + shift + h_raw[p].size() + kGuard, char(0xa5));
                        std::memcpy(padded_raw.data() + kGuard + shift, h_raw[p].data(), h_raw[p].size());
                        std::vector<char> padded_data(kGuard + shift + ref_tiled[p].size() + kGuard, char(0xa5));
                        std::vector<char> padded_aux(kGuard + shift + ref_aux[p].size() + kGuard, char(0xa5));
                        d_raw[p] = std::make_unique<Device<char>>(padded_raw.size());
                        d_data[p] = std::make_unique<Device<char>>(padded_data.size());
                        d_aux[p] = std::make_unique<Device<char>>(padded_aux.size());
                        d_raw[p]->put(padded_raw); d_data[p]->put(padded_data); d_aux[p]->put(padded_aux);
                        job.plane[p] = {d_raw[p]->p + kGuard + shift, d_data[p]->p + kGuard + shift,
                                        d_aux[p]->p + kGuard + shift, plane_nb, kinds[p], sbr, true};
                    }
                    check(tqllm_cuda::udq_gpu_split(job, st));
                    check(cudaStreamSynchronize(st));
                    for (int p = 0; p < 3; ++p) {
                        const size_t db = ref_tiled[p].size(), ab = ref_aux[p].size();
                        const auto got_data = d_data[p]->get(kGuard + shift + db + kGuard);
                        const auto got_aux = d_aux[p]->get(kGuard + shift + ab + kGuard);
                        require(std::memcmp(got_data.data() + kGuard + shift, ref_tiled[p].data(), db) == 0,
                                "tiled udq_gpu_split data plane mismatch vs tile_expert_rows");
                        require(std::memcmp(got_aux.data() + kGuard + shift, ref_aux[p].data(), ab) == 0,
                                "tiled udq_gpu_split aux plane mismatch");
                    }
                }
            }
        }
        // End-to-end bitwise parity of tiled vs untiled decode (expert_matvec2 + expert_matvec) and MMQ prefill
        // across MixedExpertCache gpu_repack (5 misses), early-dma/half_first (1 miss), and HostExpertTier.
        if (tqllm::has_mma_m16n8()) {
            const bool saved_tiled = tqllm_cuda::is_tiled_experts();
            struct RestoreTiled { bool v; ~RestoreTiled() { tqllm_cuda::set_tiled_experts(v); } } guard{saved_tiled};
            cudaStream_t ms = nullptr;
            check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
            const size_t n_h = size_t(hidden), n_f = size_t(ff), n_sl = size_t(slots);
            std::vector<__half> hx(n_h), ha(n_f * 2);
            for (int i = 0; i < hidden; ++i) hx[size_t(i)] = __float2half(0.05f * std::sin(float(i) * 0.13f + 0.2f));
            for (int i = 0; i < ff * 2; ++i) ha[size_t(i)] = __float2half(0.05f * std::cos(float(i) * 0.17f - 0.1f));
            Device<__half> dx(n_h), da(n_f * 2);
            dx.put(hx); da.put(ha);
            Device<__nv_bfloat16> dg(n_f * 2), du(n_f * 2), dd(n_h * 2);
            Device<int> dids(2);
            dids.put(std::vector<int>{0, 1});
            auto run_mode = [&](bool tiled, bool use_tier, std::vector<uint16_t> & out_dec, std::vector<uint16_t> & out_mmq) {
                tqllm_cuda::set_tiled_experts(tiled);
                MixedExpertCache c(layers, experts, hidden, ff, slots, size_t(64) << 20, source, st);
                c.set_miss_stream(ms);
                c.set_loader_miss_pipeline(true);
                c.set_tiled_experts(tiled);
                std::unique_ptr<HostExpertTier> tier;
                char * tier_mem = nullptr;
                if (use_tier) {
                    std::vector<size_t> lb(layers, 0);
                    for (int l = 0; l < layers; ++l)
                        for (int p = 0; p < 3; ++p) {
                            const int cols = p == 2 ? ff : hidden, rows = p == 2 ? hidden : ff;
                            const auto * wf = weight_format(types[l][p]);
                            lb[size_t(l)] += (wf->row_bytes(cols) + wf->aux_row_bytes(cols)) * size_t(rows);
                        }
                    const size_t tb = (lb[0] + lb[1] + lb[2]) * size_t(experts);
                    check(cudaMallocHost(reinterpret_cast<void **>(&tier_mem), tb));
                    tier = std::make_unique<HostExpertTier>(layers, experts, lb, tier_mem, tb,
                        [&](int l, int e, char * dst) {
                            size_t off = 0;
                            for (int p = 0; p < 3; ++p) {
                                const int cols = p == 2 ? ff : hidden, rows = p == 2 ? hidden : ff;
                                const auto * wf = weight_format(types[l][p]);
                                const size_t st_b = wf->row_bytes(cols) * size_t(rows), ax_b = wf->aux_row_bytes(cols) * size_t(rows);
                                const auto & d = raw[l * experts + e][p];
                                Mat m{};
                                if (tiled) {
                                    std::vector<char> tmp(st_b);
                                    require(wf->load_into(d.data(), d.size(), rows, cols, tmp.data(), st_b, dst + off + st_b, ax_b, m), "tier load");
                                    tqllm_cuda::tile_expert_rows(tmp.data(), dst + off, rows, cols, tqllm_cuda::tiled_block_bytes(wf->expert_kernel_id()));
                                } else {
                                    require(wf->load_into(d.data(), d.size(), rows, cols, dst + off, st_b, dst + off + st_b, ax_b, m), "tier load");
                                }
                                off += st_b + ax_b;
                            }
                        }, 2);
                    c.set_host_tier(tier.get(), false, false);
                }
                out_dec.clear(); out_mmq.clear();
                for (int l = 0; l < layers; ++l) {
                    c.prepare_for_compute(l, {0, 1, 2, 3, 4});  // 5 misses (gpu_repack or tier)
                    const auto sl = c.prepare_for_compute(l, {0, 5});  // 1 hit + 1 miss (repack_half or tier)
                    dids.put(sl);
                    const Mat gm = c.gate(), um = c.up(), dm = c.down();
                    if (gm.fmt == um.fmt && gm.fmt->expert_kernel_id() >= 0)
                        gm.fmt->expert_matvec2(gm, um, dx.p, dg.p, du.p, ff, dids.p, 1, 2, st);
                    else {
                        gm.fmt->expert_matvec(gm, dx.p, dg.p, ff, dids.p, 1, 2, false, st);
                        um.fmt->expert_matvec(um, dx.p, du.p, ff, dids.p, 1, 2, false, st);
                    }
                    dm.fmt->expert_matvec(dm, da.p, dd.p, hidden, dids.p, 1, 2, true, st);
                    const int gfid = gm.fmt->gemm_f32_id();
                    const size_t mq_b = tqllm_cuda::mmq_act_bytes(1, hidden);
                    Device<char> dmq(mq_b);
                    tqllm_cuda::mmq_quantize_act(dx.p, 1, hidden, dmq.p, st, tqllm_cuda::mmq_act_layout(gfid));
                    std::vector<int> hcnt(n_sl, 0), hgrp(n_sl, 0);
                    hcnt[size_t(sl[0])] = 1; hgrp[size_t(sl[0])] = 0;
                    Device<int> dcnt(n_sl), dgrp(n_sl);
                    dcnt.put(hcnt); dgrp.put(hgrp);
                    Device<int2> dtiles(16);
                    Device<__nv_bfloat16> dmmq(n_f);
                    require(tqllm_cuda::mmq_expert_gemm(gfid, static_cast<const uint8_t *>(gm.p), gm.aux, tiled, ff, hidden,
                                                        dcnt.p, hcnt.data(), dgrp.p, 1, slots, 1, dmq.p, 1, dmmq.p, dtiles.p, 16, st),
                            "tiled mmq_expert_gemm failed");
                    check(cudaStreamSynchronize(st));
                    auto append_bf16 = [](std::vector<uint16_t> & dst_v, const std::vector<__nv_bfloat16> & src_v) {
                        const size_t old = dst_v.size();
                        dst_v.resize(old + src_v.size());
                        std::memcpy(dst_v.data() + old, src_v.data(), src_v.size() * sizeof(uint16_t));
                    };
                    append_bf16(out_dec, dg.get(n_f * 2));
                    append_bf16(out_dec, du.get(n_f * 2));
                    append_bf16(out_dec, dd.get(n_h * 2));
                    append_bf16(out_mmq, dmmq.get(n_f));
                }
                if (tier) { c.set_host_tier(nullptr); check(cudaDeviceSynchronize()); check(cudaFreeHost(tier_mem)); }
                c.set_miss_stream(nullptr);
            };
            std::vector<uint16_t> ref_dec, ref_mmq, t_dec, t_mmq, ht_dec, ht_mmq;
            run_mode(false, false, ref_dec, ref_mmq);
            run_mode(true, false, t_dec, t_mmq);
            run_mode(true, true, ht_dec, ht_mmq);
            require(t_dec == ref_dec && ht_dec == ref_dec, "tiled IQ1_S/IQ2_XXS decode output not bit-identical to untiled");
            require(t_mmq == ref_mmq && ht_mmq == ref_mmq, "tiled IQ1_S/IQ2_XXS MMQ output not bit-identical to untiled");
            check(cudaStreamDestroy(ms));
        }
        check(cudaStreamDestroy(st));
    }
    std::puts("gpu repack pipeline: IQ1_S/mixed/IQ2_XXS bitwise parity, growth, release wait, tails/alignment and early-dma transitions PASS");
}
static void run() {
    // the full-device cases fill a 1 GB device (device_cap.h): on the real one the desktop sharing the card frees memory
    // while it is full, and a bank that should have evicted another fit in it
    device_cap::limit(size_t(1) << 30);
    const int layers = 4, experts = 5, hidden = 2560, ff = 640, slots = 3;
    const std::array<std::array<uint32_t, 3>, 4> types{{{18, 18, 20}, {21, 21, GGML_GSQ_Q2_0}, {22, 22, 20}, {23, 23, GGML_GSQ_Q2_0}}};
    std::vector<std::array<std::vector<char>, 3>> raw(layers * experts);
    std::mt19937 rng(73);
    for (int l = 0; l < layers; ++l) for (int id = 0; id < experts; ++id) for (int p = 0; p < 3; ++p) {
        uint64_t block, bytes; require(gguf_block_layout(types[l][p], block, bytes), "missing test layout");
        auto & data = raw[l * experts + id][p]; data.resize(uint64_t(hidden) * ff / block * bytes);
        for (auto & byte : data) byte = char(rng() & 255);
        for (size_t b = 0; b < data.size(); b += bytes) {
            const auto scale = __float2half_rn(.001f * (1 + id + l)); std::memcpy(data.data() + b, &scale, 2);
        }
    }
    int calls = 0; bool bad = false;
    auto source = [&](int l, int id) {
        ++calls; std::array<ExpertPayload, 3> payload;
        for (int p = 0; p < 3; ++p) {
            const auto & data = raw[l * experts + id][p]; payload[p] = {types[l][p], {data.data(), data.size() - (bad ? 1 : 0)}};
        }
        return payload;
    };
    const size_t budget = 32 * 1024 * 1024;
    MixedExpertCache cache(layers, experts, hidden, ff, slots, budget, source, nullptr);
    MixedExpertCache * selected = &cache;
    size_t limit = budget;  // the selected cache's budget
    auto compare = [&](int l, const std::vector<int> & ids, bool per = false) {
        auto & current = *selected;
        const auto physical = current.prepare(l, ids); current.wait_misses(); Device<int> di(ids.size()); di.put(physical);
        const int topk = 2, n = ids.size() / topk;
        const std::array<Mat, 3> matrices{current.gate(), current.up(), current.down()};
        for (int p = 0; p < 3; ++p) {
            const int cols = p == 2 ? ff : hidden, rows = p == 2 ? hidden : ff;
            std::vector<__half> x(size_t(cols) * (per ? ids.size() : n));
            for (size_t i = 0; i < x.size(); ++i) x[i] = __float2half_rn(.125f * std::sin(float(i * 5 + p)));
            Device<__half> dx(x.size()); dx.put(x);
            Device<__nv_bfloat16> dy(size_t(rows) * ids.size()), reference(rows);
            const auto & m = matrices[p]; m.fmt->expert_matvec(m, dx.p, dy.p, rows, di.p, n, topk, per, nullptr);
            const auto actual = dy.get(size_t(rows) * ids.size());
            for (size_t a = 0; a < ids.size(); ++a) {
                std::vector<void *> memory;
                Upload upload = [&](const void * data, size_t bytes) {
                    void * device = nullptr; check(cudaMalloc(&device, bytes)); memory.push_back(device);
                    check(cudaMemcpy(device, data, bytes, cudaMemcpyHostToDevice)); return static_cast<const void *>(device);
                };
                const auto expected = weight_format(types[l][p])->load(raw[l * experts + ids[a]][p], rows, cols, upload, nullptr);
                expected.fmt->matvec(expected, dx.p + (per ? a : a / topk) * cols, reference.p, 1, nullptr);
                const auto got = reference.get(rows);
                const bool equal = std::memcmp(actual.data() + a * rows, got.data(), rows * sizeof(got[0])) == 0;
                for (void * ptr : memory) cudaFree(ptr);
                require(equal, "mixed cached grouped projection differs from independent native load");
            }
        }
        require(current.stats().device_bytes <= limit && current.peak_device_bytes() <= limit, "mixed cache resident or staging budget exceeded");
    };
    for (int l = 0; l < layers; ++l) {
        compare(l, {0, 1, 1, 2}); const auto before = cache.stats(); const int fetches = calls;
        require(before.transfer_bytes >= before.device_bytes, "mixed transfers omitted bank initialization or formatted bytes");
        compare(l, {2, 0, 1, 2}, true);
        require(cache.stats().misses == before.misses && cache.stats().transfer_bytes == before.transfer_bytes && calls == fetches, "warm mixed cache fetched or copied experts");
    }
    // Both first allocation and rebuilding must fit the exact packed budget, including when every other bank is live.
    for (const int count : {1, layers}) {
        size_t exact_bytes = 0;
        for (int l = 0; l < count; ++l) exact_bytes += cache.bank_bytes(l);
        MixedExpertCache exact(count, experts, hidden, ff, slots, exact_bytes, source, nullptr);
        selected = &exact;
        for (int l = 0; l < count; ++l) exact.prepare_for_compute(l, {0, 1, 2});
        require(exact.stats().device_bytes == exact_bytes, "first builds used the exact packed budget");
        exact.release_bank(0);
        compare(0, {3, 4});
        require(exact.stats().device_bytes == exact_bytes && exact.stats().drops_budget == 0 &&
                exact.stats().bank_drops == 1, "same-capacity rebuild must fit with every other bank still live");
        selected = &cache;
    }
    // First bank build on load_into()-capable formats must not upload zero-filled bank slots over PCIe.
    {
        MixedExpertCache partial(1, experts, hidden, ff, slots, limit, source, nullptr);
        partial.prepare_for_compute(0, {0});
        const uint64_t expected_one_slot = partial.bank_bytes(0) / uint64_t(slots);
        require(partial.stats().transfer_bytes == expected_one_slot,
                "first load_into bank build transferred unpopulated zero slots");
    }
    const auto stable = cache.stats(); bool rejected = false; bad = true;
    try { cache.prepare(3, {3, 4}); } catch (const std::invalid_argument &) { rejected = true; }
    bad = false; require(rejected && cache.stats().misses == stable.misses, "bad mixed source mutated cache");
    compare(3, {0, 4}); require(cache.stats().evictions > 0, "mixed replacement did not evict");
    rejected = false; try { cache.prepare(3, {0, 1, 2, 3}); } catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "oversized mixed active set accepted");
    cache.clear(); require(cache.stats().device_bytes == 0 && cache.stats().misses == 0, "mixed clear retained bytes or counters");
    rejected = false; try { cache.gate(); } catch (const std::logic_error &) { rejected = true; }
    require(rejected, "mixed clear retained an active view");
    MixedExpertCache tiny(layers, experts, hidden, ff, slots, 1, source, nullptr);
    rejected = false; try { tiny.prepare(0, {0, 1}); } catch (const std::invalid_argument &) { rejected = true; }
    require(rejected && tiny.stats().device_bytes == 0, "too-small mixed budget leaked allocations");
    MixedExpertCache partial(layers, experts, hidden, ff, slots, 3 * 1024 * 1024, source, nullptr);
    rejected = false; try { partial.prepare(0, {0, 1}); } catch (const std::invalid_argument &) { rejected = true; }
    require(rejected && partial.stats().device_bytes == 0 && partial.peak_device_bytes() > 0,
            "partial mixed bank allocation did not roll back");
    const size_t tight_budget = 8 * 1024 * 1024;
    MixedExpertCache tight(layers, experts, hidden, ff, slots, tight_budget, source, nullptr); selected = &tight;
    for (int l : {0, 1, 2, 3, 0}) {
        compare(l, {0, 1, 1, 2}, true);
        require(tight.peak_device_bytes() <= tight_budget, "layer-bank eviction ignored staging budget");
    }
    require(tight.stats().evictions > 0 && tight.stats().misses == 15, "tight cache did not evict and reload native banks");
    std::vector<std::vector<char>> packed(raw.size());
    for (int l = 0; l < layers; ++l) for (int id = 0; id < experts; ++id) {
        auto & bytes = packed[l * experts + id];
        std::vector<void *> memory;
        Upload upload = [&](const void * data, size_t size) {
            const auto * begin = static_cast<const char *>(data);
            bytes.insert(bytes.end(), begin, begin + size);
            void * ptr = nullptr; check(cudaMalloc(&ptr, size)); memory.push_back(ptr);
            check(cudaMemcpy(ptr, data, size, cudaMemcpyHostToDevice));
            return static_cast<const void *>(ptr);
        };
        for (int p = 0; p < 3; ++p)
            weight_format(types[l][p])->load(raw[l * experts + id][p], p == 2 ? hidden : ff,
                                           p == 2 ? ff : hidden, upload, nullptr);
        check(cudaDeviceSynchronize());
        for (void * ptr : memory) check(cudaFree(ptr));
    }
    size_t packed_bytes = 0;
    for (const auto & bytes : packed) packed_bytes += bytes.size();
    char * pinned = nullptr; check(cudaMallocHost(reinterpret_cast<void **>(&pinned), packed_bytes));
    std::vector<const char *> blocks(packed.size());
    size_t at = 0;
    for (size_t i = 0; i < packed.size(); ++i) {
        blocks[i] = pinned + at; std::memcpy(pinned + at, packed[i].data(), packed[i].size()); at += packed[i].size();
    }
    cudaStream_t misses, copies;
    check(cudaStreamCreateWithFlags(&misses, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking));
    {
        {
            MixedExpertCache full_capacity(layers, experts, hidden, ff, experts, budget, source, nullptr);
            full_capacity.set_prepacked([&](int l, int id) { return blocks[l * experts + id]; }, true);
            selected = &full_capacity;
            compare(0, {0, 1, 2, 3, 4, 4});
            full_capacity.release_bank(0);
            compare(0, {0, 0});
            std::vector<int> slot_of;
            require(full_capacity.slots(0) == experts && !full_capacity.full_bank(0, slot_of),
                    "a one-expert refill must not qualify as fully resident");
            compare(0, {1, 4, 0, 0});
            require(full_capacity.resident(0, 1) && full_capacity.resident(0, 4),
                    "a packed bank with spare slots can load routed misses without streaming");
            selected = &cache;
        }
        for (const int temporary_slots : {0, 2}) {
            MixedExpertCache current(layers, experts, hidden, ff, slots, budget, source, nullptr);
            if (!temporary_slots) current.set_prepacked([&](int l, int id) { return blocks[l * experts + id]; }, true);
            current.prepare_for_compute(0, {0, 1, 2});
            check(cudaStreamSynchronize(nullptr));
            char * actual = nullptr;
            check(cudaMallocHost(reinterpret_cast<void **>(&actual), current.bank_layout(0).piece[4]));
            if (temporary_slots) current.release_bank(0);
            current.set_miss_stream(misses);
            const auto physical = current.prepare_for_compute(0, {3, 4}, temporary_slots);
            const auto layout = current.bank_layout(0);
            check(cudaMemcpyAsync(actual, layout.dst[4] + physical[1] * layout.piece[4], layout.piece[4],
                                  cudaMemcpyDeviceToHost, nullptr));
            check(cudaStreamSynchronize(nullptr));
            const size_t down_offset = layout.piece[0] + layout.piece[1] + layout.piece[2] + layout.piece[3];
            const bool match = std::memcmp(actual, blocks[4] + down_offset, layout.piece[4]) == 0;
            check(cudaFreeHost(actual));
            require(current.stats().misses == 5 && match, "prepare_for_compute did not order a replacement upload before the read");
            if (temporary_slots) {
                require(current.slots(0) == temporary_slots, "prepare_for_compute did not use the temporary capacity");
                current.release_bank(0);
                require(current.slots(0) == slots, "temporary upload changed the planned capacity");
            }
        }
        {
            MixedExpertCache current(layers, experts, hidden, ff, slots, budget, source, nullptr);
            current.set_miss_stream(misses);
            require(current.split(), "loader misses also upload on the bound miss stream");
            selected = &current;
            compare(0, {0, 1, 1, 2});
        }
        {
            MixedExpertCache current(layers, experts, hidden, ff, slots, budget, source, nullptr);
            current.set_prepacked([&](int l, int id) { return blocks[l * experts + id]; }, true);
            current.set_miss_stream(misses); selected = &current;
            for (int l = 0; l < layers; ++l) {
                compare(l, {0, 1, 1, 2});
                const auto before = current.stats();
                compare(l, {2, 0, 1, 2}, true);
                require(current.stats().transfer_bytes == before.transfer_bytes, "registered warm hit transferred bytes");
                current.prefetch(l, {3, 4, 3}, copies);
                compare(l, {4, 3, 3, 4}, true);
                compare(l, {0, 4});
            }
            require(current.prefetch_used() > 0, "registered prefetch was never consumed");
            require(current.device_staging_bytes() == 0, "a registered prepacked pack held device staging it never reads");
            current.clear(); compare(0, {0, 1});
            current.set_miss_stream(nullptr);
        }
        {   // TQueue: the cache owns its miss stream; a caller's miss stream only switches split mode on. A caller (one DecodeModel per
            // request) destroying that stream must not break the shared cache's later misses and prefetches (old: misses ran on the
            // caller's destroyed handle -> "context is destroyed", F31)
            MixedExpertCache current(layers, experts, hidden, ff, slots, budget, source, nullptr);
            current.set_prepacked([&](int l, int id) { return blocks[l * experts + id]; }, true);
            cudaStream_t m1, c1; check(cudaStreamCreateWithFlags(&m1, cudaStreamNonBlocking)); check(cudaStreamCreateWithFlags(&c1, cudaStreamNonBlocking));
            current.set_miss_stream(m1); selected = &current;
            compare(0, {0, 1}); current.prefetch(1, {3, 4}, c1); compare(1, {3, 4});
            check(cudaDeviceSynchronize()); check(cudaStreamDestroy(m1));  // the request's miss stream goes; its copy stream stays (c1)
            std::string failed;
            try { for (int l = 0; l < layers; ++l) { current.prefetch(l, {2, 4}, c1); compare(l, {2, 0, 4, 2}, true); } check(cudaDeviceSynchronize()); }
            catch (const std::exception & e) { failed = e.what(); }
            cudaGetLastError();
            if (!failed.empty()) throw std::runtime_error("cache used a caller stream after the caller destroyed it: " + failed);
            current.set_miss_stream(nullptr); check(cudaStreamDestroy(c1));
            std::puts("cache-owned miss stream: the caller's miss stream destroyed mid-split, later misses / prefetches byte-exact PASS");
        }
        {   // the same cycle against the cache's own byte budget (room for N - 1 banks): the budget eviction must not pick the
            // next layer of the cycle either. Expectation as on a full device: over K warm steps at most ceil(K N / (N - 1))
            // banks built, never more than two in one step (old: least recently used victim, all N rebuilt every step)
            auto same = [&](int, int id) { return source(1, id); };
            size_t four = 0;
            {
                MixedExpertCache probe(layers, experts, hidden, ff, slots, budget, same, nullptr);
                probe.set_prepacked([&](int, int id) { return blocks[experts + id]; }, true); probe.set_miss_stream(misses);
                for (int l = 0; l < layers; ++l) { probe.prepare(l, {0, 1}); probe.wait_misses(); }
                check(cudaStreamSynchronize(misses));
                for (int l = 0; l < layers; ++l) four += probe.bank_bytes(l);
                probe.set_miss_stream(nullptr);
            }
            MixedExpertCache current(layers, experts, hidden, ff, slots, four * 7 / 8, same, nullptr);
            current.set_prepacked([&](int, int id) { return blocks[experts + id]; }, true);
            current.set_miss_stream(misses); selected = &current;
            const int steps = 8; std::vector<uint64_t> built;
            for (int step = 0; step < steps; ++step) {
                const auto before = current.stats();
                for (int l = 0; l < layers; ++l) { current.prepare(l, {0, 1}); current.wait_misses(); }
                check(cudaStreamSynchronize(misses));
                built.push_back(current.stats().bank_builds - before.bank_builds);
            }
            int resident = 0; for (int l = 0; l < layers; ++l) resident += current.bank_bytes(l) > 0;
            std::string trace; uint64_t total = 0;
            for (int k = 1; k < steps; ++k) { total += built[size_t(k)]; trace += " " + std::to_string(built[size_t(k)]); }
            const uint64_t bound = ((steps - 1) * layers + layers - 2) / (layers - 1);
            const std::string what = "cyclic decode at the cache budget: " + std::to_string(resident) + " of " + std::to_string(layers) +
                                     " banks fit, banks built per step" + trace + " (total " + std::to_string(total) + ", bound " + std::to_string(bound) + ")";
            require(resident == layers - 1, (what + ": setup must leave room for N - 1 banks").c_str());
            require(total <= bound, what.c_str());
            for (int k = 1; k < steps; ++k) require(built[size_t(k)] <= 2, what.c_str());
            compare(1, {1, 0}, true);
            current.set_miss_stream(nullptr);
            std::printf("%s PASS\n", what.c_str());
        }
        int integrated = 0; check(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0));
        if (!integrated) {
            {   // TQueue rule 2: a guess never takes a cache slot. Old: every prefetch evicted a cached expert for an expert
                // that 30-38 % of the time was never used.
                MixedExpertCache current(layers, experts, hidden, ff, slots, budget, source, nullptr);
                current.set_prepacked([&](int l, int id) { return blocks[l * experts + id]; }, true);
                current.set_miss_stream(misses); selected = &current;
                compare(0, {0, 1, 1, 2});
                const auto before = current.stats();
                current.prefetch(0, {3, 4}, copies); check(cudaDeviceSynchronize());
                require(current.resident(0, 0) && current.resident(0, 1) && current.resident(0, 2), "a guess evicted a cached expert");
                require(current.stats().evictions == before.evictions, "a guess counted an eviction");
                compare(0, {0, 1, 1, 2}, true);
                current.set_miss_stream(nullptr);
                std::puts("TQueue: guesses never evict cached experts PASS");
            }
            {   // TQueue rules 1, 4, 5: at most two guess copies fly, a demand for a queued guess is copied once, a parked
                // expert is picked up without a second trip over the link, and every projection stays byte-exact
                MixedExpertCache current(layers, experts, hidden, ff, slots, budget, source, nullptr);
                current.set_prepacked([&](int l, int id) { return blocks[l * experts + id]; }, true);
                current.set_miss_stream(misses); selected = &current;
                current.set_guess_link_depth(2);  // these queue / promotion / drop cases need more guesses than the depth
                compare(0, {0, 1});
                const uint64_t upto = current.stats().miss_copy_bytes;
                compare(1, {0, 1});
                const uint64_t one = (current.stats().miss_copy_bytes - upto) / 2;  // one layer-1 expert
                compare(2, {0, 1}); compare(3, {0, 1});
                const auto s0 = current.stats();
                current.prefetch(1, {2, 3, 4}, copies);
                const auto s1 = current.stats();
                require(s1.pf_queued - s0.pf_queued == 3 && s1.pf_started - s0.pf_started == 2, "more than two guess copies on the link");
                require(s1.pf_copy_bytes - s0.pf_copy_bytes == 2 * one, "guess bytes differ from two experts");
                compare(1, {4, 2}, true);  // 4 was still queued (demand, one copy); 2 is parked or on its way (pickup)
                const auto s2 = current.stats();
                require(s2.pf_promoted - s1.pf_promoted == 1, "a queued guess that became a demand was not promoted");
                require(s2.miss_copy_bytes - s1.miss_copy_bytes == one, "the promoted guess was not copied exactly once");
                require(s2.pf_copy_bytes == s1.pf_copy_bytes, "a promoted guess was also copied as a guess");
                require(s2.pickups - s1.pickups == 1, "the parked expert was not picked up");
                require(s2.demand_behind_max <= 2, "a demand was issued behind more than two guess copies");
                check(cudaDeviceSynchronize());
                compare(1, {3, 3});  // parked for a layer that has run: a dead letter, still collectable
                const auto s3 = current.stats();
                require(s3.late_pickups - s2.late_pickups == 1 && s3.transfer_bytes == s2.transfer_bytes, "a late pickup crossed the link again");
                current.prefetch(2, {2, 3, 4}, copies);
                compare(2, {0, 1});  // layer 2 runs without them: the queued third guess is dropped before its copy starts
                const auto s4 = current.stats();
                require(s4.pf_expired - s3.pf_expired == 1 && s4.pf_started - s3.pf_started == 2, "a guess for a layer that ran was still copied");
                require(s4.evictions == s3.evictions && s4.miss_copy_bytes == s3.miss_copy_bytes, "guesses changed the cache");
                for (int l = 0; l < layers; ++l) { current.prefetch((l + 1) % layers, {2, 3, 4}, copies); compare(l, {2, 0, 4, 2}, true); }
                require(current.stats().demand_behind_max <= 2, "a demand was issued behind more than two guess copies");
                current.set_miss_stream(nullptr);
                std::puts("TQueue: two copies on the link / promoted guess copied once / pickup and late pickup off the link / expiry PASS");
            }
            // a full device (bank refill after a prefill borrow) must skip prefetches, not fail or leave freed staging
            for (int a = 0; a < layers; ++a) {
                MixedExpertCache current(layers, experts, hidden, ff, slots, budget, source, nullptr);
                current.set_prepacked([&](int l, int id) { return blocks[l * experts + id]; }, true);
                current.set_miss_stream(misses); selected = &current;
                for (int l = 0; l < layers; ++l) compare(l, {0, 1});
                current.prefetch(a, {2}, copies); check(cudaStreamSynchronize(copies));
                std::vector<void *> hog;
                for (size_t chunk = size_t(64) << 20; chunk >= (size_t(1) << 20); chunk /= 2)
                    for (void * p = nullptr; cudaMalloc(&p, chunk) == cudaSuccess; p = nullptr) hog.push_back(p);
                cudaGetLastError();
                std::string failed;
                for (int l = 0; l < layers; ++l) try { current.prefetch(l, {3, 4}, copies); } catch (const std::exception & e) { if (failed.empty()) failed = e.what(); }
                check(cudaStreamSynchronize(copies));
                for (void * p : hog) check(cudaFree(p));
                try { current.prefetch(a, {4, 2}, copies); compare(a, {2, 4}, true); } catch (const std::exception & e) { if (failed.empty()) failed = e.what(); }
                if (!failed.empty()) throw std::runtime_error("prefetch on a full device, staged from layer " + std::to_string(a) + ": " + failed);
                current.set_miss_stream(nullptr);
            }
            std::puts("prefetch on a full device: skipped, staging stays valid, later prefetches byte-exact PASS");
            {   // a bank needed on a full device evicts another bank instead of failing (a long context's
                // attention state takes the room the banks had at start-up)
                MixedExpertCache current(layers, experts, hidden, ff, slots, budget, source, nullptr);
                current.set_prepacked([&](int l, int id) { return blocks[l * experts + id]; }, true);
                current.set_miss_stream(misses); selected = &current;
                for (int l = 0; l + 1 < layers; ++l) compare(l, {0, 1});
                std::vector<void *> hog;
                for (size_t chunk = size_t(64) << 20; chunk >= (size_t(1) << 20); chunk /= 2)
                    for (void * p = nullptr; cudaMalloc(&p, chunk) == cudaSuccess; p = nullptr) hog.push_back(p);
                cudaGetLastError();
                const auto ev0 = current.stats().evictions;
                std::string failed;
                try { compare(layers - 1, {2, 4}, true); } catch (const std::exception & e) { failed = e.what(); }
                for (void * p : hog) check(cudaFree(p));
                if (!failed.empty()) throw std::runtime_error("bank on a full device: " + failed);
                require(current.stats().evictions > ev0, "bank on a full device: nothing was evicted");
                compare(0, {0, 3}, true);  // an evicted layer comes back byte-exact
                current.set_miss_stream(nullptr);
            }
            {   // set_build_keep: a new bank drops another one before the free memory falls under the keep (#410); a bank
                // without another one to drop is built all the same, and 0 ends it
                MixedExpertCache current(layers, experts, hidden, ff, slots, budget, source, nullptr);
                current.set_prepacked([&](int l, int id) { return blocks[l * experts + id]; }, true);
                current.set_miss_stream(misses); selected = &current;
                current.set_build_keep(size_t(1) << 50);  // more than any card has
                compare(0, {0, 1}); compare(1, {2, 4}, true);
                require(!current.bank_ready(0) && current.bank_ready(1), "build keep: the new bank did not make room first");
                current.set_build_keep(0);
                compare(0, {0, 3}, true);
                require(current.bank_ready(0) && current.bank_ready(1), "build keep 0: a bank was dropped with memory free");
                current.set_miss_stream(nullptr);
            }
            std::puts("bank on a full device: a bank evicted, new bank and reloaded bank byte-exact PASS");
            {   // decode reads the layers in a fixed cycle. With room for c = N - 1 of N banks, even the best choice rebuilds N / (N - 1)
                // banks per step on average (here 4 / 3; 48 layers: 1.02). Expectation: over K warm steps at most ceil(K N / (N - 1))
                // rebuilt layers, never more than two in one step. Old: the least recently used victim is the next layer of the cycle,
                // so every layer evicted the next and all N rebuilt every step (0.5 % expert hits at 128K on a 3090). All layers here
                // hold layer 1's experts: one format and one bank size, like a real model's layers.
                auto same = [&](int, int id) { return source(1, id); };
                MixedExpertCache current(layers, experts, hidden, ff, slots, budget, same, nullptr);
                current.set_prepacked([&](int, int id) { return blocks[experts + id]; }, true);
                current.set_miss_stream(misses); selected = &current;
                for (int l = 0; l < layers; ++l) { current.prepare(l, {0, 1}); current.wait_misses(); }
                current.release_bank(0);
                std::vector<void *> hog;
                for (size_t chunk = size_t(64) << 20; chunk >= (size_t(1) << 20); chunk /= 2)
                    for (void * p = nullptr; cudaMalloc(&p, chunk) == cudaSuccess; p = nullptr) hog.push_back(p);
                cudaGetLastError();
                const int steps = 8, active = 2;
                std::string failed; std::vector<uint64_t> rebuilt; int resident = 0;
                try {
                    for (int step = 0; step < steps; ++step) {
                        const auto before = current.stats();
                        for (int l = 0; l < layers; ++l) { current.prepare(l, {0, 1}); current.wait_misses(); }
                        check(cudaStreamSynchronize(misses));
                        rebuilt.push_back((current.stats().misses - before.misses) / active);
                    }
                    for (int l = 0; l < layers; ++l) resident += current.bank_bytes(l) > 0;
                } catch (const std::exception & e) { failed = e.what(); }
                for (void * p : hog) check(cudaFree(p));
                if (!failed.empty()) throw std::runtime_error("cyclic decode on a full device: " + failed);
                std::string trace; uint64_t total = 0;
                for (int k = 1; k < steps; ++k) { total += rebuilt[size_t(k)]; trace += " " + std::to_string(rebuilt[size_t(k)]); }
                const uint64_t bound = ((steps - 1) * layers + layers - 2) / (layers - 1);
                const std::string what = "cyclic decode on a full device: " + std::to_string(resident) + " of " + std::to_string(layers) +
                                         " banks fit, rebuilt layers per step" + trace + " (total " + std::to_string(total) + ", bound " + std::to_string(bound) + ")";
                require(resident == layers - 1, (what + ": setup must leave room for N - 1 banks").c_str());
                require(total <= bound, what.c_str());
                for (int k = 1; k < steps; ++k) require(rebuilt[size_t(k)] <= 2, what.c_str());
                compare(1, {1, 0}, true);  // a rebuilt bank stays byte-exact
                current.set_miss_stream(nullptr);
                std::printf("%s PASS\n", what.c_str());
            }
        }
        check(cudaStreamSynchronize(misses)); check(cudaStreamSynchronize(copies));
        std::printf("registered prepacked misses %s: byte-exact projections / mixed formats / duplicates / prefetch / eviction / reset PASS\n",
                    "mapped scatter");
    }
    {   // 10-29 review: a failing copy inside a batched call must not leave the slot reading as a permanent hit on stale
        // bytes. Pre-create layer 2's bank, then inject a missing host-tier block for expert 1 inside the upload loop after
        // expert 0 has already been queued into batch_commit - the exception must roll back expert 0's residency mark.
        MixedExpertCache rb(layers, experts, hidden, ff, slots, budget, source, nullptr);
        rb.set_prepacked([&](int l, int id) -> const char * {
            return blocks[size_t(l) * size_t(experts) + size_t(id)];
        }, true);
        rb.set_miss_stream(misses);
        rb.prepare(2, {2}); rb.wait_misses();
        require(rb.resident(2, 2), "rollback test: bank setup failed");
        const size_t l2_bytes = packed[size_t(2) * size_t(experts)].size();
        char * tier_mem = nullptr; check(cudaMallocHost(reinterpret_cast<void **>(&tier_mem), l2_bytes));
        std::vector<size_t> tier_sizes(size_t(layers), 0);
        tier_sizes[2] = l2_bytes;
        HostExpertTier tiny_tier(layers, experts, tier_sizes, tier_mem, l2_bytes,
            [&](int l, int id, char * dst) { std::memcpy(dst, blocks[size_t(l) * size_t(experts) + size_t(id)], packed[size_t(l) * size_t(experts) + size_t(id)].size()); }, 1);
        rb.set_host_tier(&tiny_tier);
        rb.set_prepacked([&](int l, int id) -> const char * {
            return id == 1 ? nullptr : blocks[size_t(l) * size_t(experts) + size_t(id)];
        }, true);
        bool threw = false;
        try { rb.prepare(2, {0, 1}); rb.wait_misses(); } catch (const std::exception &) { threw = true; }
        require(threw, "rollback test: the injected failure did not propagate");
        require(rb.resident(2, 2), "rollback test: pre-existing resident expert should remain resident");
        require(!rb.resident(2, 0), "rollback test: a miss queued into a batch stayed resident after a later miss in the same call failed");
        rb.set_host_tier(nullptr);
        check(cudaFreeHost(tier_mem));
        rb.set_prepacked([&](int l, int id) { return blocks[size_t(l) * size_t(experts) + size_t(id)]; }, true);
        selected = &rb; compare(2, {0, 0}, true); selected = &cache;
        std::puts("mixed cache: a failed batch rolls back the residency it queued, byte-exact on retry PASS");
    }
    check(cudaStreamDestroy(copies)); check(cudaStreamDestroy(misses)); check(cudaFreeHost(pinned));
    std::printf("cache owned-device peak=%zu tight-budget=%zu bytes (includes loader staging)\n", tight.peak_device_bytes(), tight_budget);
    {  // per-layer slots: each bank holds its own count, projections stay byte-exact, the per-layer limit is enforced
        MixedExpertCache layered(layers, experts, hidden, ff, slots, budget, source, nullptr);
        layered.set_layer_slots({2, 5, 3, 4}); selected = &layered;
        require(layered.slots() == 5 && layered.slots(0) == 2 && layered.slots(3) == 4, "per-layer slot counts not reported");
        compare(1, {0, 1, 2, 3, 4, 4}, true); compare(0, {3, 4}); compare(2, {0, 2, 4, 0}, true); compare(3, {1, 2, 3, 4});
        compare(0, {0, 1}); compare(1, {4, 3, 2, 1, 0, 0}, true);
        bool refused = false;
        try { layered.prepare(0, {0, 1, 2}); } catch (const std::invalid_argument &) { refused = true; }
        require(refused, "a layer took more experts than its own slots");
        refused = false;
        try { layered.set_layer_slots({3, 3, 3, 3}); } catch (const std::logic_error &) { refused = true; }
        require(refused, "per-layer slots changed after the first bank");
        selected = &cache;
        std::puts("per-layer slots 2/5/3/4: byte-exact projections / own limit / set-once PASS");
    }
    {
        MixedExpertCache fixed(layers, experts, hidden, ff, slots, budget, source, nullptr);
        fixed.prepare(0, {0, 1});
        fixed.release_bank(0);
        const int cap = fixed.temporary_bank_slots(0, 1);
        require(cap == 1, "borrowed prefill should select a temporary one-slot bank");
        fixed.prepare(0, {0}, cap);
        require(fixed.slots(0) == 1, "prefill did not use the capped bank");
        fixed.release_bank(0);
        fixed.prepare(0, {0});
        require(fixed.slots(0) == slots, "prefill overwrote the fixed bank's decode capacity");
        std::puts("temporary fixed-bank cap restores on refill PASS");
    }
    {   // regrow after a long prompt: every bank built at its floor grows to its target with the experts it held, and no
        // layer is left without a bank (old: regrow released the banks for "the next prepare" to rebuild, the refill took
        // the freed memory first, and decode built those layers' banks by evicting their neighbours: 26 tok/s at 128K)
        auto same = [&](int, int id) { return source(1, id); };
        MixedExpertCache grown(layers, experts, hidden, ff, slots, budget, same, nullptr);
        size_t fr = 0, tot = 0; check(cudaMemGetInfo(&fr, &tot));
        grown.set_layer_tiers(std::vector<int>(size_t(layers), 1), tot);  // keep the whole device free: banks start at their floor
        for (int l = 0; l < layers; ++l) { grown.prepare(l, {l % experts}); grown.wait_misses(); }  // first banks: target (size unknown before)
        for (int l = 0; l < layers; ++l) grown.release_bank(l);  // lent to a long prompt, then refilled at the floor
        for (int l = 0; l < layers; ++l) { grown.prepare(l, {l % experts}); grown.wait_misses(); }
        for (int l = 0; l < layers; ++l) require(grown.slots(l) == 1, "regrow setup: banks must start at their floor");
        const int reads0 = calls;
        const int n = grown.regrow(0);
        // the held experts are copied on the device, not read and uploaded from the host again (11-16: the regrow after a
        // 128K prompt re-uploaded every bank over PCIe, ~0.4 s before the second token)
        require(calls == reads0, ("regrow read " + std::to_string(calls - reads0) + " held experts from the host again").c_str());
        std::string missing;
        for (int l = 0; l < layers; ++l) {
            if (!grown.bank_ready(l)) missing += " layer " + std::to_string(l) + " has no bank;";
            else if (!grown.resident(l, l % experts)) missing += " layer " + std::to_string(l) + " lost expert " + std::to_string(l % experts) + ";";
            else if (grown.slots(l) != slots) missing += " layer " + std::to_string(l) + " at " + std::to_string(grown.slots(l)) + " slots;";
        }
        require(n == layers && missing.empty(), ("regrow: " + std::to_string(n) + " of " + std::to_string(layers) + " grown;" + missing).c_str());
        selected = &grown; compare(1, {1, 0}, true);
        selected = &cache;
        std::puts("regrow: every floor bank grown to its target in place, experts kept, byte-exact PASS");
    }
    {   // regrow after a shrink_to_free: a kept K/V grown for a longer prompt (32K then 128K on one sequence) gave slots back
        // and lowered the targets; the next request with nothing kept regrows every bank to the plan (11-19: the targets
        // stayed lowered and every later short request ran on 12.0 of 15.8 GB of banks, 3.7 GB free on an RTX 3090)
        auto same = [&](int, int id) { return source(1, id); };
        MixedExpertCache s(layers, experts, hidden, ff, slots, 2 * budget, same, nullptr);
        s.set_layer_tiers(std::vector<int>(size_t(layers), 1), 0);
        for (int l = 0; l < layers; ++l) { s.prepare(l, {0, 1, 2}); s.wait_misses(); }
        for (int l = 0; l < layers; ++l) require(s.slots(l) == slots, "shrink setup: banks must start at the plan");
        const size_t per = s.bank_bytes(0) / size_t(slots);
        require(s.shrink_to_free(size_t(layers) * per * 2, 1) == layers, "shrink setup: every bank gives slots back");
        for (int l = 0; l < layers; ++l) require(s.slots(l) < slots, "shrink setup: banks must be below the plan");
        const int n = s.regrow(0);
        std::string low;
        for (int l = 0; l < layers; ++l) if (s.slots(l) != slots) low += " layer " + std::to_string(l) + " at " + std::to_string(s.slots(l)) + ";";
        require(n == layers && low.empty(), ("regrow after shrink: " + std::to_string(n) + " of " + std::to_string(layers) + " back to the plan;" + low).c_str());
        selected = &s; limit = 2 * budget; compare(1, {2, 1}, true); selected = &cache; limit = budget;
        const uint64_t gen0 = s.bank_gen(0), gen1 = s.bank_gen(1);
        s.release_bank(0);
        require(s.bank_gen(0) > gen0 && s.bank_gen(1) == gen1, "bank_gen increments per-layer without invalidating peer layers");
        std::puts("regrow after shrink_to_free: every bank back at the plan's target PASS");
    }
    run_expert_regrow_checks(source, layers, experts, slots, hidden, ff, budget);
    {   // decode-time growth after a long prompt (10-28: 3.6 GB of VRAM stayed idle in a 128K decode at 133 slots / layer
        // while Strata held ~172): every bank grows into the free memory, keeps its experts, and takes the layer's most routed
        // missing experts into the new slots
        auto same = [&](int, int id) { return source(1, id); };
        MixedExpertCache g(layers, experts, hidden, ff, 2, 2 * budget, same, nullptr);  // room for a bank and its grown copy
        for (int l = 0; l < layers; ++l) { g.prepare(l, {0, 1}); g.wait_misses(); }
        for (int l = 0; l < layers; ++l) for (int r = 0; r < 3; ++r) { g.prepare(l, {4}); g.wait_misses(); }  // 4 is this prompt's hot expert
        std::vector<std::vector<int>> held(layers);
        for (int l = 0; l < layers; ++l) for (int e = 0; e < experts; ++e) if (g.resident(l, e)) held[size_t(l)].push_back(e);
        const int reads0 = calls;
        const int n = g.grow_into(0, 4);
        int added = 0;
        for (int l = 0; l < layers; ++l) for (int e = 0; e < experts; ++e)
            if (g.resident(l, e) && std::find(held[size_t(l)].begin(), held[size_t(l)].end(), e) == held[size_t(l)].end()) ++added;
        require(calls - reads0 == added, ("grow_into read " + std::to_string(calls - reads0) + " experts from the host for " +
                                          std::to_string(added) + " new ones: held experts must be copied on the device").c_str());
        std::string bad;
        for (int l = 0; l < layers; ++l) {
            if (g.slots(l) != 4) bad += " layer " + std::to_string(l) + " at " + std::to_string(g.slots(l)) + " slots;";
            for (int e : held[size_t(l)]) if (!g.resident(l, e)) bad += " layer " + std::to_string(l) + " lost " + std::to_string(e) + ";";
            if (!g.resident(l, 4)) bad += " layer " + std::to_string(l) + " hot expert 4 not resident;";
        }
        require(n == layers && bad.empty(), ("grow_into: " + std::to_string(n) + " of " + std::to_string(layers) + " grown;" + bad).c_str());
        require(g.grow_into(0, 4) == 0, "grow_into at the cap grew again");
        selected = &g; limit = 2 * budget; compare(1, {4, 0}, true); selected = &cache; limit = budget;
        for (int l = 0; l < layers; ++l) g.release_bank(l);  // the next long prompt borrows them back
        require(g.stats().device_bytes == 0, "grown banks did not release");
        std::puts("grow_into: banks grow into free memory with their experts and the hot ones, byte-exact, released by the next prompt PASS");
    }
    {   // victim on a PCIe card: experts hot in an earlier request leave once the new request's set is used (decayed count);
        // the lifetime count kept them resident for ~90 calls of a 3-expert working set in 3 slots (one miss per call)
        int dev = 0, coherent = 0; check(cudaGetDevice(&dev));
        if (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) coherent = 0;
        if (!coherent) {
            MixedExpertCache v(layers, experts, hidden, ff, slots, budget, source, nullptr);
            for (int k = 0; k < 1000; ++k) (void) v.prepare(0, {0, 1});
            const uint64_t before = v.stats().misses;
            const std::vector<std::vector<int>> work{{2, 3}, {3, 4}, {2, 4}};
            for (int k = 0; k < 60; ++k) (void) v.prepare(0, work[size_t(k % 3)]);
            const uint64_t missed = v.stats().misses - before;
            require(missed <= 25, ("stale hot experts held their slots: " + std::to_string(missed) + " misses in 60 calls").c_str());
            selected = &v; compare(0, {2, 3, 4, 2}); selected = &cache;
            for (int e : {2, 3, 4}) require(v.resident(0, e), "the new working set is not resident");
            std::printf("victim: stale hot experts leave, %llu misses in 60 calls PASS\n", (unsigned long long) missed);
        }
    }
    {   // UdqLoader::load_into() byte-for-byte parity with UdqLoader::load() across all 5 UDQ types.
        struct Spec { uint32_t type; int blk_bytes; const char * name; };
        const std::vector<Spec> specs = {
            {19, 50, "IQ1_S"}, {16, 66, "IQ2_XXS"}, {17, 74, "IQ2_XS"}, {22, 82, "IQ2_S"}, {10, 84, "Q2_K"}
        };
        const int rows = 8, cols = 512;
        const int nb = rows * cols / 256;
        for (const auto & sp : specs) {
            const WeightFormat * wf = weight_format(sp.type);
            require(wf && wf->has_load_into(), (std::string("missing load_into for ") + sp.name).c_str());
            std::vector<char> raw(size_t(nb) * size_t(sp.blk_bytes));
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = char((i * 37 + sp.type * 13 + 5) & 0xff);
            std::vector<std::vector<char>> ref_pieces;
            Upload capture = [&](const void * data, size_t bytes) -> const void * {
                ref_pieces.emplace_back(static_cast<const char *>(data), static_cast<const char *>(data) + bytes);
                return ref_pieces.back().data();
            };
            const Mat ref = wf->load(raw, rows, cols, capture, nullptr);
            require(ref_pieces.size() == 2, (std::string("unexpected upload piece count for ") + sp.name).c_str());
            std::vector<char> dst_p(ref_pieces[0].size(), 0x5a), dst_aux(ref_pieces[1].size(), 0x5a);
            Mat got{};
            require(wf->load_into(raw.data(), raw.size(), rows, cols, dst_p.data(), dst_p.size(),
                                  dst_aux.data(), dst_aux.size(), got),
                    (std::string("load_into refused valid sizes for ") + sp.name).c_str());
            require(got.fmt == ref.fmt && got.type == ref.type && got.rows == ref.rows && got.cols == ref.cols,
                    (std::string("load_into metadata mismatch for ") + sp.name).c_str());
            require(dst_p == ref_pieces[0] && dst_aux == ref_pieces[1],
                    (std::string("load_into byte mismatch vs load() for ") + sp.name).c_str());
            require(wf->has_row_split_load_into(), (std::string("missing row-split load_into for ") + sp.name).c_str());
            std::vector<char> half_p(ref_pieces[0].size(), 0x3c), half_aux(ref_pieces[1].size(), 0x3c);
            for (int part = 0; part < 2; ++part) {
                Mat hgot{};
                require(wf->load_into(raw.data() + size_t(part) * (raw.size() / 2), raw.size() / 2, rows / 2, cols,
                                      half_p.data() + size_t(part) * (half_p.size() / 2), half_p.size() / 2,
                                      half_aux.data() + size_t(part) * (half_aux.size() / 2), half_aux.size() / 2, hgot),
                        (std::string("row-split load_into refused valid half for ") + sp.name).c_str());
                require(hgot.fmt == ref.fmt && hgot.type == ref.type && hgot.rows == rows / 2 && hgot.cols == cols,
                        (std::string("row-split load_into metadata mismatch for ") + sp.name).c_str());
            }
            require(half_p == ref_pieces[0] && half_aux == ref_pieces[1],
                    (std::string("row-split load_into byte mismatch vs load() for ") + sp.name).c_str());
            require(!wf->load_into(raw.data(), raw.size() - 1, rows, cols, dst_p.data(), dst_p.size(),
                                   dst_aux.data(), dst_aux.size(), got),
                    (std::string("load_into accepted truncated raw for ") + sp.name).c_str());
            require(!wf->load_into(raw.data(), raw.size(), rows, cols, dst_p.data(), dst_p.size() - 1,
                                   dst_aux.data(), dst_aux.size(), got),
                    (std::string("load_into accepted undersized dst_p for ") + sp.name).c_str());
        }
        std::puts("UdqLoader::load_into byte-for-byte parity across IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S/Q2_K PASS");
    }
    {   // Unregistered prepacked + alternating large/small miss batches (regression: device_staging_bytes independence).
        MixedExpertCache unreg(layers, experts, hidden, ff, slots, budget, source, nullptr);
        unreg.set_prepacked([&](int l, int id) { return (id == 0 || id == 1) ? packed[l * experts + id].data() : nullptr; }, false);
        selected = &unreg;
        compare(0, {2, 3, 4, 2});  // 3 loader misses -> grows staging + device_staging to 3 experts
        const size_t dev3 = unreg.device_staging_bytes();
        require(dev3 >= 3 * packed[0].size(), "device_staging_bytes smaller than 3 experts");
        compare(1, {2, 2});        // 1 loader miss on cold layer 1 -> swaps staging <-> staging_alt (1-expert alt)
        require(unreg.device_staging_bytes() == dev3, "device_staging_bytes shrank after small host staging swap");
        compare(2, {2, 2});        // 1 loader miss on cold layer 2 -> swaps back to 3-expert staging
        require(unreg.device_staging_bytes() == dev3, "device_staging_bytes changed after returning to large host staging");
        compare(0, {0, 1});        // 2 unregistered prepacked misses
        compare(1, {0, 1, 3, 0});  // mixed 2 unregistered prepacked + 1 loader miss on layer 1 (only 2 resident)
        require(unreg.device_staging_bytes() >= dev3, "device_staging_bytes shrank after mixed prepacked+loader batch");
        selected = &cache;
        std::puts("unregistered prepacked + alternating staging/device_staging sizes PASS");
    }
    {   // Adaptive ARC-Heat scan-resistant prefill + decode probation + ranking.
        const int cap = 64, exps = 80;
        MixedExpertCache::Source src_a = [&](int, int e) -> std::array<ExpertPayload, 3> {
            const auto & r = raw[size_t(e % experts)];
            return {{{types[0][0], {r[0].data(), r[0].size()}},
                     {types[0][1], {r[1].data(), r[1].size()}},
                     {types[0][2], {r[2].data(), r[2].size()}}}};
        };
        MixedExpertCache arc(1, exps, hidden, ff, cap, size_t(1) << 30, src_a, nullptr);
        arc.set_adaptive_heat(true);
        // Warm bank with 64 experts (0..63) and heavily decode experts 0..3 so they are top-4 blended residents.
        std::vector<int> init_ids(static_cast<size_t>(cap));
        for (int e = 0; e < cap; ++e) init_ids[size_t(e)] = e;
        arc.prepare_for_compute(0, init_ids);
        for (int step = 0; step < 6; ++step) arc.prepare_for_compute(0, {0, 1, 2, 3});
        // Stream 8 cold prefill misses (64..71) with protect_scan=true: scan_slots_for(64)==8, top 56 survive!
        std::vector<int> tc(static_cast<size_t>(exps), 0), tot(static_cast<size_t>(exps), 1);
        for (int e = 0; e < 4; ++e) tc[size_t(e)] = 10;
        const auto proj = arc.begin_prefill_window(0, tc, tot, cap, false);
        require(!proj.empty() && proj[0] > proj[64] && proj[3] > proj[64],
                "adaptive prefill projects hot residents above cold on both PCIe and host-coherent GPUs");
        arc.prepare_prefill_lot(0, {0, 1, 2, 3}, 0, false);
        arc.prepare_prefill_lot(0, {64, 65, 66, 67, 68, 69, 70, 71}, 0, true);
        arc.wait_misses();
        for (int e = 0; e < 4; ++e)
            require(arc.resident(0, e), "adaptive prefill scan protection preserved top hot residents");
        const auto hot = arc.hot_resident_experts(0);
        require(hot.size() == size_t(cap) && hot[0] < 4 && hot[3] < 4, "hot_resident_experts ranks by blended ARC-Heat");
        // Ping-pong disjoint in_use prefill lots on miss_stream (4 + 4 across the 8 scan slots):
        cudaStream_t ms = nullptr;
        require(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking) == cudaSuccess, "create miss stream");
        arc.set_miss_stream(ms);
        arc.set_loader_miss_pipeline(true);
        const auto s_a = arc.prepare_prefill_lot(0, {64, 65, 66, 67}, 0, true);
        arc.wait_misses();
        const auto s_b = arc.prepare_prefill_lot(0, {68, 69, 70, 71}, 0, true);
        arc.wait_misses();
        // s_b must have landed in slots disjoint from s_a (ping-pong overlap with MMQ on s_a).
        for (int a : s_a) for (int b : s_b)
            require(a != b, "ping-pong prefill lot overlapped in-use slots of previous lot");
        arc.set_miss_stream(nullptr);
        cudaStreamDestroy(ms);
        std::puts("adaptive ARC-Heat scan-resistant prefill, ping-pong disjoint overlap & ranking PASS");
    }
    {   // Demand-only HostExpertTier + prepare_prefill_lot disjoint ping-pong + set_loader_drip refill.
        const int cap = 64, exps = 80;
        MixedExpertCache::Source src_t = [&](int, int e) -> std::array<ExpertPayload, 3> {
            const auto & r = raw[size_t(e % experts)];
            return {{{types[0][0], {r[0].data(), r[0].size()}},
                     {types[0][1], {r[1].data(), r[1].size()}},
                     {types[0][2], {r[2].data(), r[2].size()}}}};
        };
        const size_t blk_bytes = packed[0].size();
        const size_t tier_bytes = size_t(exps) * blk_bytes;
        char * tier_mem = nullptr;
        check(cudaMallocHost(reinterpret_cast<void **>(&tier_mem), tier_bytes));
        HostExpertTier tier(1, exps, {blk_bytes}, tier_mem, tier_bytes,
                            [&](int, int e, char * dst) { std::memcpy(dst, packed[size_t(e % experts)].data(), blk_bytes); }, 2);
        cudaStream_t ms = nullptr;
        check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        {
            MixedExpertCache tc(1, exps, hidden, ff, cap, size_t(1) << 30, src_t, nullptr);
            tc.set_miss_stream(ms);
            tc.set_adaptive_heat(true);
            tc.set_loader_drip(true);
            tc.set_host_tier(&tier, /*prefetch=*/false, /*copy_back=*/false);
            // Warm bank with 64 experts, heat 0..3 as top-4 protected residents, then ping-pong with interleaved hit sub-lot.
            std::vector<int> init_ids(static_cast<size_t>(cap));
            for (int e = 0; e < cap; ++e) init_ids[size_t(e)] = e;
            tc.prepare_for_compute(0, init_ids);
            for (int step = 0; step < 6; ++step) tc.prepare_for_compute(0, {0, 1, 2, 3});
            const auto s_a = tc.prepare_prefill_lot(0, {64, 65, 66, 67}, 0, true);
            tc.wait_misses();
            // Interleaved pure-hit resident sub-lot must not break disjoint scan-slot ping-pong for the next cold lot.
            const auto s_hit = tc.prepare_prefill_lot(0, {0, 1, 2, 3}, 0, false);
            require(tc.last_missed() == std::vector<uint8_t>(4, 0), "interleaved protected resident sub-lot must have 0 misses");
            tc.wait_misses();
            const auto s_b = tc.prepare_prefill_lot(0, {68, 69, 70, 71}, 0, true);
            tc.wait_misses();
            for (int a : s_a) for (int b : s_b)
                require(a != b, "host-tier ping-pong prefill lot overlapped in-use slots of previous lot");
            for (int h : s_hit) for (int b : s_b)
                require(h != b, "host-tier cold lot overlapped interleaved resident sub-lot slots");
            // Release bank, seed 4 experts, queue 6 more, and verify drip_refill fills via host tier with zero D2H demotes.
            tc.release_bank(0);
            tc.prepare_for_compute(0, {0, 1, 2, 3});
            tc.queue_refill(0, {4, 5, 6, 7, 8, 9});
            const int dripped = tc.drip_refill(size_t(1) << 30);
            require(dripped == 6, "host-tier loader drip did not refill queued experts");
            require(tier.stats().demotes == 0, "inclusive host tier must perform zero D2H demotes");
            for (int e = 0; e < 10; ++e) require(tc.resident(0, e), "host-tier dripped expert not resident");
            tc.prepare_for_compute(0, {4, 5});
            // Multi-token prepare_verify must preserve hot residents under repeated speculative misses.
            for (int e = 0; e < cap; ++e) init_ids[size_t(e)] = e;
            tc.prepare_for_compute(0, init_ids);
            for (int step = 0; step < 12; ++step) tc.prepare_for_compute(0, {0, 1, 2, 3, 4, 5});
            for (int step = 0; step < 8; ++step) {
                const int b = 64 + (step % 2) * 8;
                tc.prepare_verify(0, {0, 1, b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7}, 5);
                tc.wait_misses();
            }
            for (int e = 0; e < 6; ++e)
                require(tc.resident(0, e), "prepare_verify must preserve hot decode residents");

            // Deferred verify heat + commit_verify_heat: rejected speculative misses get zero heat/age promotion
            // and are evicted before warm residents, while committed anchor experts keep top rank.
            for (int e = 0; e < cap; ++e) init_ids[size_t(e)] = e;
            tc.prepare_for_compute(0, init_ids);
            for (int step = 0; step < 12; ++step) tc.prepare_for_compute(0, {0, 1, 2, 3, 4, 5});
            tc.prepare_verify(0, {0, 1, 64, 65, 66, 67, 68, 69}, 4, /*defer_heat=*/true);
            tc.wait_misses();
            tc.commit_verify_heat(0, {0, 1}, 1);  // only anchor token 0 committed; 64..69 were rejected drafts
            const auto ranked = tc.hot_resident_experts(0);
            require(ranked.size() == size_t(cap), "deferred verify hot_resident_experts size mismatch");
            for (int i = 0; i < 6; ++i)
                require(ranked[size_t(i)] < 6, "committed hot residents must remain top-6 after deferred verify");
            // Next 6 misses must evict the rejected speculative experts (64..69) before warm decode residents (0..5).
            tc.prepare_for_compute(0, {70, 71, 72, 73, 74, 75});
            for (int e = 0; e < 6; ++e)
                require(tc.resident(0, e), "warm residents survived eviction after rejected speculative verify");
            int rej_left = 0;
            for (int e = 64; e <= 69; ++e) if (tc.resident(0, e)) ++rej_left;
            require(rej_left == 0, "rejected speculative misses (age=0) must be evicted first");

            // Multi-wave deferred prepare_verify (including verify_tokens == 1 sub-wave) + commit(0) cleanup.
            for (int e = 0; e < cap; ++e) init_ids[size_t(e)] = e;
            tc.prepare_for_compute(0, init_ids);
            for (int step = 0; step < 8; ++step) tc.prepare_for_compute(0, {0, 1, 2, 3, 4, 5});
            // Wave 1 (1 token, deferred): mixes hot {0,1} with cold {64,65}; wave 2 (2 tokens, deferred): {66..69}.
            tc.prepare_verify(0, {0, 1, 64, 65}, 1, /*defer_heat=*/true);
            tc.wait_misses();
            tc.prepare_verify(0, {66, 67, 68, 69}, 2, /*defer_heat=*/true);
            tc.wait_misses();
            // commit(0) must clear pending verify_misses without corrupting subsequent commits.
            tc.commit_verify_heat(0, nullptr, 0, 0);
            tc.prepare_for_compute(0, {70, 71, 72, 73, 74, 75});
            for (int e = 0; e < 6; ++e)
                require(tc.resident(0, e), "commit(0) deferred multi-wave verify preserved warm decode residents");
            int rej_mw = 0;
            for (int e = 64; e <= 69; ++e) if (tc.resident(0, e)) ++rej_mw;
            require(rej_mw == 0, "commit(0) deferred multi-wave misses (age=0) must be evicted first");
            tc.set_miss_stream(nullptr);
        }
        check(cudaStreamDestroy(ms));
        check(cudaFreeHost(tier_mem));
        std::puts("host-tier disjoint ping-pong prefill & loader drip refill PASS");
    }
    std::puts("mixed IQ3_XXS/IQ3_S/IQ2_S/IQ4_XS + IQ4_NL/Q2_0 banks: cold/warm/grouped/duplicates/per-expert/eviction/budget/clear PASS");
}
static void run_x3_streamed_bank() {
    if (!tqllm::has_mma_m16n8()) return;
    const auto * wf = expert_weight_format(GGML_X3);
    require(wf != nullptr && wf->has_load_into() && wf->has_expert_matvec(), "X3 expert format capabilities");

    // hidden=512: down's rows are one full 512 column group; ff=256: gate/up end in a partial group (rows % 128 == 0),
    // which the native expert GEMM takes too
    constexpr int layers = 2, experts = 8, slots = 4, hidden = 512, ff = 256, words = 32;
    auto make_x3_rec = [](int rows, int cols, uint32_t seed) {
        const X3Record rec = x3_record_make(uint32_t(rows), uint32_t(cols), words, X3_CODEC_MUL1);
        const size_t tb = size_t(rows / 16) * size_t(cols / 16) * size_t(words) * 2;
        const size_t sb = size_t(cols) * 2, vb = size_t(rows) * 2;
        std::vector<char> raw(sizeof rec + tb + sb + vb);
        std::memcpy(raw.data(), &rec, sizeof rec);
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> byte_d(0, 255);
        for (size_t i = 0; i < tb; ++i) raw[sizeof rec + i] = char(uint8_t(byte_d(rng)));
        const uint16_t pos1 = 0x3c00u, neg1 = 0xbc00u;  // +/- 1.0 FP16 Hadamard sign flips
        for (int i = 0; i < cols; ++i) {
            const uint16_t s = (rng() & 1u) ? pos1 : neg1;
            std::memcpy(raw.data() + sizeof rec + tb + size_t(i) * 2, &s, 2);
        }
        for (int i = 0; i < rows; ++i) {
            const uint16_t s = (rng() & 1u) ? 0x3400u : 0xb400u;  // +/- 0.25 FP16
            std::memcpy(raw.data() + sizeof rec + tb + sb + size_t(i) * 2, &s, 2);
        }
        return raw;
    };

    std::array<std::array<std::vector<char>, 3>, layers * experts> raw;
    for (int l = 0; l < layers; ++l)
        for (int e = 0; e < experts; ++e) {
            const uint32_t base = uint32_t(1000 + l * 100 + e * 7);
            raw[size_t(l * experts + e)][0] = make_x3_rec(ff, hidden, base + 0);
            raw[size_t(l * experts + e)][1] = make_x3_rec(ff, hidden, base + 1);
            raw[size_t(l * experts + e)][2] = make_x3_rec(hidden, ff, base + 2);
        }

    // Validate slot layout + reject corrupted record.
    size_t gu_body = 0, dn_body = 0;
    require(wf->expert_slot_layout(GGML_X3, ff, hidden, raw[0][0].size(), gu_body) &&
            gu_body == raw[0][0].size() - sizeof(X3Record), "X3 gate/up slot_layout strips X3Record");
    require(wf->expert_slot_layout(GGML_X3, hidden, ff, raw[0][2].size(), dn_body) &&
            dn_body == raw[0][2].size() - sizeof(X3Record), "X3 down slot_layout strips X3Record");
    size_t gu_body2 = 0;
    require(wf->expert_slot_layout(GGML_X3, ff, hidden, gu_body, gu_body2) && gu_body2 == gu_body,
            "X3 slot_layout accepts prepacked body size");
    {
        auto bad = raw[0][0];
        bad[0] ^= 0x55;
        bool threw = false;
        try { wf->validate_expert_slot(bad.data(), bad.size(), ff, hidden); }
        catch (const std::exception &) { threw = true; }
        require(threw, "X3 validate_expert_slot rejects corrupted X3Record");
    }

    // Dense reference banks for layer 0 (all 8 experts resident via X3Format::load).
    std::vector<void *> owned;
    auto cleanup = [&] { for (void * p : owned) cudaFree(p); owned.clear(); };
    auto up_fn = [&](const void * src, size_t n) -> const void * {
        void * p = nullptr;
        check(cudaMalloc(&p, n));
        owned.push_back(p);
        check(cudaMemcpy(p, src, n, cudaMemcpyHostToDevice));
        check(cudaStreamSynchronize(cudaStreamPerThread));
        return p;
    };
    cudaStream_t st = nullptr, ms = nullptr;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
    try {
        // Inputs for n=1, n=3 dedup, n=18 (> XW_MAX_N sub-chunk), and grouped expert_gemm.
        constexpr int kMaxN = 18, topk = 2;
        std::vector<__half> hx(size_t(kMaxN) * hidden), ha(size_t(kMaxN * topk) * ff);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(0.08f * std::sin(float(i) * 0.11f + 0.3f));
        for (size_t i = 0; i < ha.size(); ++i) ha[i] = __float2half(0.08f * std::cos(float(i) * 0.13f - 0.2f));
        Device<__half> dx(hx.size()), da(ha.size());
        dx.put(hx); da.put(ha);
        Device<__nv_bfloat16> dgu_ref(2 * size_t(kMaxN * topk) * ff), dgu_got(2 * size_t(kMaxN * topk) * ff);
        Device<__nv_bfloat16> ddn_ref(size_t(kMaxN * topk) * hidden), ddn_got(size_t(kMaxN * topk) * hidden);

        MixedExpertCache::Source src = [&](int l, int e) -> std::array<ExpertPayload, 3> {
            const auto & r = raw[size_t(l * experts + e)];
            return {{{GGML_X3, {r[0].data(), r[0].size()}},
                     {GGML_X3, {r[1].data(), r[1].size()}},
                     {GGML_X3, {r[2].data(), r[2].size()}}}};
        };

        // 0) CUDA graph capture safety on uniform X3 bank BEFORE any warm_expert_bank / MixedExpertCache::create / load:
        //    unwarmed capture must throw rather than cudaMalloc inside capture; MixedExpertCache auto-warms and replays
        //    bit-identically.
        {
            const size_t gu_off = size_t(kMaxN * topk) * ff;
            Device<int> dids0{size_t(topk)};
            dids0.put(std::vector<int>{0, 0});
            const void * d_raw0 = up_fn(raw[0][0].data() + sizeof(X3Record), gu_body);
            const Mat unwarmed{d_raw0, GGML_X3, ff, hidden, nullptr, wf, nullptr, uint32_t(gu_body)};

            bool threw_unwarmed = false;
            check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            try {
                unwarmed.fmt->expert_matvec(unwarmed, dx.p, dgu_got.p, ff, dids0.p, 1, topk, false, st);
            } catch (const std::exception & e) {
                threw_unwarmed = std::string(e.what()).find("not warmed before CUDA graph capture") != std::string::npos;
            }
            cudaGraph_t bad_gr = nullptr;
            (void) cudaStreamEndCapture(st, &bad_gr);
            if (bad_gr) cudaGraphDestroy(bad_gr);
            (void) cudaGetLastError();
            require(threw_unwarmed, "X3 uniform bank capture without warm_expert_bank must throw");

            MixedExpertCache gcache(layers, experts, hidden, ff, slots, size_t(256) << 20, src, st);
            const auto sl0 = gcache.prepare_for_compute(0, {0, 1});
            const Mat g0 = gcache.gate(), u0 = gcache.up(), d0 = gcache.down();
            dids0.put(sl0);
            g0.fmt->expert_matvec2(g0, u0, dx.p, dgu_ref.p, dgu_ref.p + gu_off, ff, dids0.p, 1, topk, st);
            d0.fmt->expert_matvec(d0, da.p, ddn_ref.p, hidden, dids0.p, 1, topk, true, st);
            check(cudaStreamSynchronize(st));

            check(cudaMemsetAsync(dgu_got.p, 0, 2 * size_t(kMaxN * topk) * ff * sizeof(__nv_bfloat16), st));
            check(cudaMemsetAsync(ddn_got.p, 0, size_t(kMaxN * topk) * hidden * sizeof(__nv_bfloat16), st));
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t exec = nullptr;
            check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            try {
                g0.fmt->expert_matvec2(g0, u0, dx.p, dgu_got.p, dgu_got.p + gu_off, ff, dids0.p, 1, topk, st);
                d0.fmt->expert_matvec(d0, da.p, ddn_got.p, hidden, dids0.p, 1, topk, true, st);
            } catch (...) {
                (void) cudaStreamEndCapture(st, &gr);
                if (gr) cudaGraphDestroy(gr);
                throw;
            }
            check(cudaStreamEndCapture(st, &gr));
            check(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
            check(cudaGraphLaunch(exec, st));
            check(cudaStreamSynchronize(st));
            check(cudaGraphExecDestroy(exec));
            check(cudaGraphDestroy(gr));

            const auto ga_ref = dgu_ref.get(size_t(topk) * ff), ga_got = dgu_got.get(size_t(topk) * ff);
            const auto gb_ref = dgu_ref.get(gu_off + size_t(topk) * ff), gb_got = dgu_got.get(gu_off + size_t(topk) * ff);
            const auto dn_ref = ddn_ref.get(size_t(topk) * hidden), dn_got = ddn_got.get(size_t(topk) * hidden);
            require(std::memcmp(ga_ref.data(), ga_got.data(), size_t(topk) * ff * 2) == 0 &&
                    std::memcmp(gb_ref.data() + gu_off, gb_got.data() + gu_off, size_t(topk) * ff * 2) == 0 &&
                    std::memcmp(dn_ref.data(), dn_got.data(), size_t(topk) * hidden * 2) == 0,
                    "X3 warmed uniform bank CUDA graph replay differs from eager");
        }

        std::array<Mat, 3> ref_m{};
        for (int p = 0; p < 3; ++p) {
            std::vector<char> cat;
            for (int e = 0; e < experts; ++e)
                cat.insert(cat.end(), raw[size_t(e)][size_t(p)].begin(), raw[size_t(e)][size_t(p)].end());
            const int rows = p == 2 ? hidden : ff, cols = p == 2 ? ff : hidden;
            ref_m[size_t(p)] = wf->load(cat, experts * rows, cols, up_fn, st);
        }
        check(cudaStreamSynchronize(st));
        auto verify_cache = [&](MixedExpertCache & cache, const char * tag) {
            // Force eviction across 8 experts in 4-slot bank first.
            cache.prepare_for_compute(0, {0, 1, 2, 3});
            cache.prepare_for_compute(0, {4, 5, 6, 7});
            // Active 3-token verify batch touching 4 distinct experts {1, 3, 5, 7}.
            const std::vector<int> req_e = {1, 5,  5, 7,  3, 1};
            const auto sl = cache.prepare_for_compute(0, req_e);
            const Mat g = cache.gate(), u = cache.up(), d = cache.down();
            require(g.fmt->can_expert_matvec2(g, u, ff), "X3 uniform bank must support can_expert_matvec2");

            Device<int> dids_ref(size_t(kMaxN * topk)), dids_got(size_t(kMaxN * topk));
            // 1) n=1 paired gate+up + down.
            dids_ref.put(std::vector<int>{req_e[0], req_e[1]});
            dids_got.put(std::vector<int>{sl[0], sl[1]});
            const size_t gu_off = size_t(kMaxN * topk) * ff;
            ref_m[0].fmt->expert_matvec2(ref_m[0], ref_m[1], dx.p, dgu_ref.p, dgu_ref.p + gu_off, ff, dids_ref.p, 1, topk, st);
            g.fmt->expert_matvec2(g, u, dx.p, dgu_got.p, dgu_got.p + gu_off, ff, dids_got.p, 1, topk, st);
            ref_m[2].fmt->expert_matvec(ref_m[2], da.p, ddn_ref.p, hidden, dids_ref.p, 1, topk, true, st);
            d.fmt->expert_matvec(d, da.p, ddn_got.p, hidden, dids_got.p, 1, topk, true, st);
            check(cudaStreamSynchronize(st));
            auto cmp_bf16 = [](Device<__nv_bfloat16> & a, Device<__nv_bfloat16> & b, size_t off, size_t n, const char * msg) {
                const auto va = a.get(off + n), vb = b.get(off + n);
                require(std::memcmp(va.data() + off, vb.data() + off, n * 2) == 0, msg);
            };
            cmp_bf16(dgu_ref, dgu_got, 0, size_t(topk) * ff, tag);
            cmp_bf16(dgu_ref, dgu_got, gu_off, size_t(topk) * ff, tag);
            cmp_bf16(ddn_ref, ddn_got, 0, size_t(topk) * hidden, tag);

            // 2) n=3 dedup paired gate+up + down.
            dids_ref.put(req_e); dids_got.put(sl);
            ref_m[0].fmt->expert_matvec2(ref_m[0], ref_m[1], dx.p, dgu_ref.p, dgu_ref.p + gu_off, ff, dids_ref.p, 3, topk, st);
            g.fmt->expert_matvec2(g, u, dx.p, dgu_got.p, dgu_got.p + gu_off, ff, dids_got.p, 3, topk, st);
            ref_m[2].fmt->expert_matvec(ref_m[2], da.p, ddn_ref.p, hidden, dids_ref.p, 3, topk, true, st);
            d.fmt->expert_matvec(d, da.p, ddn_got.p, hidden, dids_got.p, 3, topk, true, st);
            check(cudaStreamSynchronize(st));
            cmp_bf16(dgu_ref, dgu_got, 0, size_t(3 * topk) * ff, tag);
            cmp_bf16(dgu_ref, dgu_got, gu_off, size_t(3 * topk) * ff, tag);
            cmp_bf16(ddn_ref, ddn_got, 0, size_t(3 * topk) * hidden, tag);

            // 3) n=18 (> XW_MAX_N=16) sub-chunked expert_matvec2 + down.
            std::vector<int> e18(kMaxN * topk), s18(kMaxN * topk);
            for (int i = 0; i < kMaxN * topk; ++i) { e18[size_t(i)] = req_e[size_t(i % 6)]; s18[size_t(i)] = sl[size_t(i % 6)]; }
            dids_ref.put(e18); dids_got.put(s18);
            ref_m[0].fmt->expert_matvec2(ref_m[0], ref_m[1], dx.p, dgu_ref.p, dgu_ref.p + gu_off, ff, dids_ref.p, kMaxN, topk, st);
            g.fmt->expert_matvec2(g, u, dx.p, dgu_got.p, dgu_got.p + gu_off, ff, dids_got.p, kMaxN, topk, st);
            ref_m[2].fmt->expert_matvec(ref_m[2], da.p, ddn_ref.p, hidden, dids_ref.p, kMaxN, topk, true, st);
            d.fmt->expert_matvec(d, da.p, ddn_got.p, hidden, dids_got.p, kMaxN, topk, true, st);
            check(cudaStreamSynchronize(st));
            cmp_bf16(dgu_ref, dgu_got, 0, size_t(kMaxN * topk) * ff, tag);
            cmp_bf16(dgu_ref, dgu_got, gu_off, size_t(kMaxN * topk) * ff, tag);
            cmp_bf16(ddn_ref, ddn_got, 0, size_t(kMaxN * topk) * hidden, tag);

            // 4) Grouped expert_gemm: both gate (rows=256 cuBLAS) and down (rows=512 pmoe) + empty counts guard.
            constexpr int cap_g = 4;
            std::vector<int> rc(experts, 0), rg(experts * cap_g, 0), gc(slots, 0), gg(slots * cap_g, 0);
            for (int a = 0; a < 6; ++a) {
                const int re = req_e[size_t(a)], gs = sl[size_t(a)];
                rg[size_t(re) * cap_g + size_t(rc[size_t(re)]++)] = a;
                gg[size_t(gs) * cap_g + size_t(gc[size_t(gs)]++)] = a;
            }
            Device<int> drc(experts), drg(experts * cap_g), dgc(slots), dgg(slots * cap_g), dzero(slots);
            drc.put(rc); drg.put(rg); dgc.put(gc); dgg.put(gg); dzero.put(std::vector<int>(slots, 0));
            require(g.fmt->expert_gemm(g, dx.p, dgu_got.p, ff, dzero.p, dgg.p, cap_g, slots, topk, false, st),
                    "X3 uniform expert_gemm empty counts guard");
            require(ref_m[0].fmt->expert_gemm(ref_m[0], dx.p, dgu_ref.p, ff, drc.p, drg.p, cap_g, experts, topk, false, st) &&
                    g.fmt->expert_gemm(g, dx.p, dgu_got.p, ff, dgc.p, dgg.p, cap_g, slots, topk, false, st),
                    "X3 gate expert_gemm (cuBLAS path)");
            require(ref_m[2].fmt->expert_gemm(ref_m[2], da.p, ddn_ref.p, hidden, drc.p, drg.p, cap_g, experts, 1, true, st) &&
                    d.fmt->expert_gemm(d, da.p, ddn_got.p, hidden, dgc.p, dgg.p, cap_g, slots, 1, true, st),
                    "X3 down expert_gemm (pmoe path)");
            check(cudaStreamSynchronize(st));
            cmp_bf16(dgu_ref, dgu_got, 0, size_t(6) * ff, tag);
            cmp_bf16(ddn_ref, ddn_got, 0, size_t(6) * hidden, tag);
        };

        // Direct streamed MixedExpertCache (no host tier, loader pipeline ON).
        {
            MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(256) << 20, src, st);
            cache.set_miss_stream(ms);
            cache.set_loader_miss_pipeline(true);
            verify_cache(cache, "X3 streamed uniform bank differs from dense reference");
        }
        // HostExpertTier-backed MixedExpertCache (load_into strips X3Record into pinned tier, validate_prepacked).
        {
            const size_t slot_total = 2 * gu_body + dn_body;
            const size_t tier_bytes = size_t(layers * experts) * slot_total;
            char * tier_mem = nullptr;
            check(cudaMallocHost(reinterpret_cast<void **>(&tier_mem), tier_bytes));
            try {
                HostExpertTier tier(layers, experts, {slot_total, slot_total}, tier_mem, tier_bytes,
                    [&](int l, int e, char * dst) {
                        size_t off = 0;
                        for (int p = 0; p < 3; ++p) {
                            const int rows = p == 2 ? hidden : ff, cols = p == 2 ? ff : hidden;
                            const size_t sb = p == 2 ? dn_body : gu_body;
                            const auto & r = raw[size_t(l * experts + e)][size_t(p)];
                            Mat out{};
                            require(wf->load_into(r.data(), r.size(), rows, cols, dst + off, sb, nullptr, 0, out),
                                    "X3 host tier load_into failed");
                            off += sb;
                        }
                    }, 2);
                MixedExpertCache cache(layers, experts, hidden, ff, slots, size_t(256) << 20, src, st);
                cache.set_miss_stream(ms);
                cache.set_host_tier(&tier, false, false);
                verify_cache(cache, "X3 host-tier uniform bank differs from dense reference");
                require(tier.stats().loads > 0, "X3 host tier did not serve experts");
                cache.set_miss_stream(nullptr);
            } catch (...) {
                cudaFreeHost(tier_mem);
                throw;
            }
            check(cudaFreeHost(tier_mem));
        }
        cleanup();
    } catch (...) {
        cleanup();
        cudaStreamDestroy(ms);
        cudaStreamDestroy(st);
        throw;
    }
    check(cudaStreamDestroy(ms));
    check(cudaStreamDestroy(st));
    std::puts("X3 streamed uniform expert bank (load_into, matvec/matvec2/sub-chunk, cuBLAS+pmoe gemm, host tier) PASS");
}

static void run_direct_file_loader_bypass() {
    constexpr int hidden = 512, ff = 256, slots = 10, experts = 16;
    // Layer 0: IQ1_M (29, CPU repack + half_first); Layer 1: IQ1_S (19, GPU repack when >= 5 misses).
    const std::array<std::array<uint32_t, 3>, 2> types{{{29, 29, 29}, {19, 19, 19}}};
    std::array<std::array<std::vector<char>, 3>, 2 * experts> raw;
    std::array<std::array<uint64_t, 3>, 2 * experts> offsets{};
    std::mt19937 rng(20261220);

    const auto fpath = (std::filesystem::temp_directory_path() /
                        ("mixed_cache_direct_" + std::to_string(os::process_id()) + ".bin")).string();
    struct Cleanup {
        std::string p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
    } cleanup{fpath};

    uint64_t cursor = 123;  // intentionally unaligned to exercise 4 KiB O_DIRECT bounce alignment
    {
        std::ofstream out(fpath, std::ios::binary);
        std::vector<char> pad(cursor, 0);
        out.write(pad.data(), std::streamsize(pad.size()));
        for (int l = 0; l < 2; ++l) {
            for (int e = 0; e < experts; ++e) {
                for (int p = 0; p < 3; ++p) {
                    uint64_t blk = 0, bpb = 0;
                    require(gguf_block_layout(types[l][p], blk, bpb), "direct file test layout");
                    auto & d = raw[l * experts + e][p];
                    d.resize(size_t(hidden) * size_t(ff) / size_t(blk) * size_t(bpb));
                    for (char & c : d) c = char((rng() % 251) + 1);
                    offsets[l * experts + e][p] = cursor;
                    out.write(d.data(), std::streamsize(d.size()));
                    cursor += d.size();
                }
            }
        }
    }
    os::ReadFile rf(fpath);
    require(rf.ok(), "open direct_file test shard");

    // Poisoned all-zero fallback buffer: proves MixedExpertCache reads from direct_file->read_direct_at, not bytes.data.
    std::vector<char> poisoned(size_t(hidden) * size_t(ff), 0);
    auto ref_src = [&](int l, int e) {
        std::array<ExpertPayload, 3> out{};
        for (int p = 0; p < 3; ++p) {
            const auto & d = raw[l * experts + e][p];
            out[size_t(p)] = {types[l][p], {d.data(), d.size()}};
        }
        return out;
    };
    auto direct_src = [&](int l, int e) {
        std::array<ExpertPayload, 3> out{};
        for (int p = 0; p < 3; ++p) {
            const auto & d = raw[l * experts + e][p];
            out[size_t(p)] = {types[l][p], {poisoned.data(), d.size()}, {}, false, &rf, offsets[l * experts + e][p]};
        }
        return out;
    };

    cudaStream_t compute = nullptr, misses = nullptr;
    check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&misses, cudaStreamNonBlocking));
    auto dump_bank = [&](MixedExpertCache & c, int l) {
        const auto lay = c.bank_layout(l);
        size_t total = 0;
        for (size_t piece : lay.piece) total += piece * slots;
        std::vector<char> host(total);
        size_t off = 0;
        for (int p = 0; p < 6; ++p) {
            const size_t b = lay.piece[p] * slots;
            if (b) {
                check(cudaMemcpy(host.data() + off, lay.dst[p], b, cudaMemcpyDeviceToHost));
                off += b;
            }
        }
        return host;
    };

    MixedExpertCache ref_c(2, experts, hidden, ff, slots, size_t(64) << 20, ref_src, compute);
    MixedExpertCache dir_c(2, experts, hidden, ff, slots, size_t(64) << 20, direct_src, compute);
    for (auto * c : {&ref_c, &dir_c}) {
        c->set_miss_stream(misses);
        c->set_loader_miss_pipeline(true);
    }
    // 1) Layer 0 (IQ1_M): 1-expert half_first early_dma, then 9-expert multi-lot pipeline:
    ref_c.prepare_for_compute(0, {0});
    dir_c.prepare_for_compute(0, {0});
    ref_c.prepare_for_compute(0, {1, 2, 3, 4, 5, 6, 7, 8, 9});
    dir_c.prepare_for_compute(0, {1, 2, 3, 4, 5, 6, 7, 8, 9});
    check(cudaStreamSynchronize(compute));
    require(dump_bank(ref_c, 0) == dump_bank(dir_c, 0), "direct_file O_DIRECT IQ1_M bank differs from mmap reference");

    // 2) Layer 1 (IQ1_S): 6-expert GPU repack path:
    ref_c.prepare_for_compute(1, {0, 1, 2, 3, 4, 5});
    dir_c.prepare_for_compute(1, {0, 1, 2, 3, 4, 5});
    check(cudaStreamSynchronize(compute));
    require(dump_bank(ref_c, 1) == dump_bank(dir_c, 1), "direct_file O_DIRECT IQ1_S gpu_repack bank differs from mmap reference");

    ref_c.set_miss_stream(nullptr);
    dir_c.set_miss_stream(nullptr);
    check(cudaStreamDestroy(misses));
    check(cudaStreamDestroy(compute));
    std::puts("direct_file O_DIRECT loader bypass (half_first, multi-lot pipeline, gpu_repack) PASS");
}

int main() { try { run_loader_pipeline(); run_small_miss_early_dma(); run_gpu_repack_pipeline(); run_x3_streamed_bank(); run_direct_file_loader_bypass(); run(); return 0; } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; } }
