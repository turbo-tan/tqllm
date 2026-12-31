// In-process TpComm (src/core/tp_comm_inproc.cpp) and LockstepEngine cleanup tests.
#include "../src/core/split_bounds.hpp"
#include "../src/core/tp_comm.hpp"
#include "../src/engine/lockstep.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;
void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

bool same(const std::vector<float> & a, const std::vector<float> & b, const char * what) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "%s: size mismatch %zu vs %zu\n", what, a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            std::fprintf(stderr, "%s: diff at %zu: %g vs %g\n", what, i, a[i], b[i]);
            return false;
        }
    }
    return true;
}

std::vector<float> pattern(size_t n, int seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = float((i * 7919u + unsigned(seed) * 104729u) % 1000u) * 0.25f - 100.f;
    return v;
}

void run_pair_test(const std::vector<int> & devices, const char * label) {
    using tqllm::TpComm;
    auto comms = TpComm::make_inproc(devices);
    check(comms.size() == 2 && comms[0]->rank() == 0 && comms[1]->rank() == 1, "two endpoints");
    check(comms[0]->world() == 2 && comms[0]->local_ranks() == 2, "local_ranks matches world");
    for (int r = 0; r < 2; ++r) {
        const auto & ranks = comms[size_t(r)]->ranks();
        check(ranks.size() == 2, "inproc two rank infos");
        if (ranks.size() == 2) {
            check(ranks[0].rank == 0 && ranks[1].rank == 1, "inproc rank indices");
            check(!ranks[0].host.empty() && ranks[0].host == ranks[1].host, "inproc rank hosts");
            check(!ranks[0].bus.empty() && !ranks[1].bus.empty(), "inproc rank PCI bus IDs");
            check(!ranks[0].name.empty() && !ranks[1].name.empty(), "inproc rank device names");
            check(ranks[0].total_bytes > 0 && ranks[1].total_bytes > 0, "inproc rank total VRAM");
            if (devices[0] != devices[1]) check(ranks[0].bus != ranks[1].bus, "distinct GPUs report distinct PCI bus IDs");
        }
        comms[size_t(r)]->set_layer_range(0, 0, 14);
        comms[size_t(r)]->set_layer_range(1, 14, 40);
        check(comms[size_t(r)]->ranks()[0].layer_start == 0 && comms[size_t(r)]->ranks()[0].layer_end == 14 &&
              comms[size_t(r)]->ranks()[1].layer_start == 14 && comms[size_t(r)]->ranks()[1].layer_end == 40,
              "inproc layer ranges stored on TpComm ranks");
    }

    std::atomic<int> peer_failures{0};
    auto worker = [&](int rank) {
        if (cudaSetDevice(devices[size_t(rank)]) != cudaSuccess) {
            ++peer_failures;
            return;
        }
        TpComm & tp = *comms[size_t(rank)];
        const int other = 1 - rank;
        cudaStream_t s = nullptr;
        cudaStreamCreate(&s);

        auto up = [&](float * d, const std::vector<float> & v) {
            cudaMemcpyAsync(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, s);
        };

        for (size_t n : {size_t(1000), size_t(20) << 20}) {
            float * d = nullptr;
            cudaMalloc(&d, n * sizeof(float));
            const auto mine = pattern(n, rank);
            std::vector<float> got(n);
            up(d, mine);
            if (rank == 0) {
                tp.send(d, n * sizeof(float), other, s);
                tp.recv(d, n * sizeof(float), other, s);
            } else {
                tp.recv(d, n * sizeof(float), other, s);
                tp.send(d, n * sizeof(float), other, s);
            }
            cudaStreamSynchronize(s);
            cudaMemcpy(got.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
            if (!same(got, pattern(n, 0), label)) ++peer_failures;

            // Bidirectional grouped send+recv in one group_begin/group_end.
            float * d2 = nullptr;
            cudaMalloc(&d2, n * sizeof(float));
            up(d, mine);
            tp.group_begin();
            tp.send(d, n * sizeof(float), other, s);
            tp.recv(d2, n * sizeof(float), other, s);
            tp.group_end();
            cudaStreamSynchronize(s);
            cudaMemcpy(got.data(), d2, n * sizeof(float), cudaMemcpyDeviceToHost);
            if (!same(got, pattern(n, other), "grouped swap")) ++peer_failures;
            cudaFree(d2);

            // all_reduce_sum
            up(d, mine);
            tp.all_reduce_sum(d, n, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(got.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
            const auto a = pattern(n, 0), b = pattern(n, 1);
            bool ok = true;
            for (size_t i = 0; i < n && ok; ++i) ok = (got[i] == a[i] + b[i]);
            if (!ok) ++peer_failures;
            cudaFree(d);
        }

        {   // broadcast + all_gather + consecutive ctl_all_gather
            const size_t n = 4096;
            float * d = nullptr;
            float * g = nullptr;
            cudaMalloc(&d, n * sizeof(float));
            cudaMalloc(&g, 2 * n * sizeof(float));
            up(d, pattern(n, 10 + rank));
            tp.all_gather(d, g, n * sizeof(float), s);
            tp.broadcast(d, n * sizeof(float), 1, s);
            cudaStreamSynchronize(s);
            std::vector<float> all(2 * n), b(n);
            cudaMemcpy(all.data(), g, 2 * n * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
            if (!same(std::vector<float>(all.begin(), all.begin() + n), pattern(n, 10), "ag0") ||
                !same(std::vector<float>(all.begin() + n, all.end()), pattern(n, 11), "ag1") ||
                !same(b, pattern(n, 11), "bcast")) {
                ++peer_failures;
            }
            cudaFree(d);
            cudaFree(g);
        }

        for (uint64_t iter = 0; iter < 4; ++iter) {
            const uint64_t mine = iter * 100u + uint64_t(rank);
            std::array<uint64_t, 2> gathered{};
            tp.ctl_all_gather(&mine, gathered.data(), sizeof mine);
            if (gathered[0] != iter * 100u || gathered[1] != iter * 100u + 1u) ++peer_failures;
        }
        tp.ctl_all_gather(nullptr, nullptr, 0);

        int ping = 77 + rank, pong = -1;
        tp.ctl_send(&ping, sizeof ping);
        tp.ctl_recv(&pong, sizeof pong);
        if (pong != 77 + other) ++peer_failures;

        if (rank == 0) {
            uint32_t * tok = nullptr;
            cudaMalloc(&tok, sizeof(*tok));
            tp.broadcast(tok, sizeof(*tok), 1, s);
            if (cudaStreamSynchronize(s) != cudaSuccess || tp.alive()) ++peer_failures;
            cudaFree(tok);
        } else {
            // Give rank 0 a moment to enter broadcast() so shutdown() tests waking an in-flight receive.
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            tp.shutdown();
        }
        cudaStreamDestroy(s);
    };

    std::thread t0(worker, 0);
    std::thread t1(worker, 1);
    t0.join();
    t1.join();
    check(peer_failures.load() == 0, label);
}

struct DummyChannel final : tqllm::ByteChannel {
    std::mutex m;
    std::condition_variable cv;
    std::deque<char> q;
    bool closed = false;
    void send(const void * p, size_t n) override {
        const auto * c = static_cast<const char *>(p);
        std::lock_guard<std::mutex> lk(m);
        q.insert(q.end(), c, c + n);
        cv.notify_all();
    }
    void recv(void * p, size_t n) override {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return q.size() >= n || closed; });
        if (q.size() < n) throw std::runtime_error("closed");
        auto * c = static_cast<char *>(p);
        for (size_t i = 0; i < n; ++i) { c[i] = q.front(); q.pop_front(); }
    }
    bool alive() const noexcept override { return !closed; }
    void shutdown() noexcept override {
        std::lock_guard<std::mutex> lk(m);
        closed = true;
        cv.notify_all();
    }
};

struct TinyEngine final : tqllm::Engine {
    std::atomic<int> * steps = nullptr;
    explicit TinyEngine(std::atomic<int> * s) : steps(s) {}
    uint32_t step(uint32_t id, uint32_t, bool, float *) override {
        ++(*steps);
        return id + 1;
    }
    void synchronize() override {}
    uint32_t layers() const override { return 4; }
    uint32_t hidden() const override { return 8; }
    uint32_t vocab() const override { return 16; }
    uint32_t eos() const override { return 0; }
    uint32_t context() const override { return 64; }
};

void run_lockstep_cleanup_test() {
    auto ch = std::make_shared<DummyChannel>();
    std::atomic<int> s0{0}, s1{0};
    auto r0 = std::make_unique<tqllm::LockstepEngine>(std::make_unique<TinyEngine>(&s0), ch, 0);
    auto r1 = std::make_unique<tqllm::LockstepEngine>(std::make_unique<TinyEngine>(&s1), ch, 1);
    std::atomic<bool> follower_done{false};
    std::thread th([&] {
        r1->follow();
        r1.reset();
        follower_done.store(true, std::memory_order_release);
    });
    r0->attach_cleanup([&th] { if (th.joinable()) th.join(); });
    check(r0->step(10, 0, true, nullptr) == 11, "rank 0 step return");
    r0->stop_followers();
    check(follower_done.load(std::memory_order_acquire), "stop_followers joined follower thread");
    check(s0.load() == 1 && s1.load() == 1, "both ranks executed step once");
    r0.reset();
}

void run_shutdown_wakeup_test() {
    using tqllm::TpComm;
    // Stress concurrent shutdown() waking a peer blocked in ctl_all_gather (no lost wakeup, no lock inversion).
    for (int iter = 0; iter < 200; ++iter) {
        auto comms = TpComm::make_inproc({0, 0});
        std::atomic<bool> threw_abort{false};
        std::thread follower([&] {
            int32_t mine = iter;
            std::array<int32_t, 2> all{};
            try {
                comms[1]->ctl_all_gather(&mine, all.data(), sizeof mine);
            } catch (const std::runtime_error & e) {
                if (std::string(e.what()).find("another rank went away") != std::string::npos) {
                    threw_abort.store(true, std::memory_order_release);
                }
            }
        });
        if ((iter & 1) == 0) std::this_thread::yield();
        comms[0]->shutdown();
        follower.join();
        check(threw_abort.load(std::memory_order_acquire) && !comms[1]->alive(),
              "shutdown wakes ctl_all_gather peer with aborted error");
    }
    // Also verify shutdown wakes a peer blocked in ctl_recv.
    for (int iter = 0; iter < 100; ++iter) {
        auto comms = TpComm::make_inproc({0, 0});
        std::atomic<bool> threw_abort{false};
        std::thread follower([&] {
            int32_t val = 0;
            try {
                comms[1]->ctl_recv(&val, sizeof val);
            } catch (const std::runtime_error & e) {
                if (std::string(e.what()).find("another rank went away") != std::string::npos) {
                    threw_abort.store(true, std::memory_order_release);
                }
            }
        });
        if ((iter & 1) == 0) std::this_thread::yield();
        comms[0]->shutdown();
        follower.join();
        check(threw_abort.load(std::memory_order_acquire) && !comms[1]->alive(),
              "shutdown wakes ctl_recv peer with aborted error");
    }
}

void run_gather_mismatch_test() {
    using tqllm::TpComm;
    enum class Outcome { ok, mismatch, aborted, length, other };
    auto run_case = [](const std::vector<size_t> & sizes) {
        std::vector<int> devs(sizes.size(), 0);
        auto comms = TpComm::make_inproc(devs);
        std::vector<Outcome> out(sizes.size(), Outcome::other);
        auto run_rank = [&](size_t r) {
            std::array<uint8_t, 24> mine{}, all{};
            const size_t nbytes = sizes[r];
            try {
                comms[r]->ctl_all_gather(nbytes ? mine.data() : nullptr,
                                         nbytes ? all.data() : nullptr, nbytes);
                out[r] = Outcome::ok;
            } catch (const std::length_error &) {
                out[r] = Outcome::length;
            } catch (const std::runtime_error & e) {
                const std::string msg = e.what();
                if (msg.find("size mismatch") != std::string::npos) out[r] = Outcome::mismatch;
                else if (msg.find("another rank went away") != std::string::npos) out[r] = Outcome::aborted;
            } catch (...) {
            }
        };
        std::vector<std::thread> workers;
        workers.reserve(sizes.size() - 1);
        for (size_t r = 1; r < sizes.size(); ++r) workers.emplace_back(run_rank, r);
        run_rank(0);
        for (auto & th : workers) th.join();
        bool any_alive = false;
        for (const auto & c : comms) any_alive = any_alive || c->alive();
        return std::pair{out, any_alive};
    };

    for (const std::vector<size_t> & sizes : {std::vector<size_t>{4, 8},
                                              std::vector<size_t>{8, 4},
                                              std::vector<size_t>{0, 8},
                                              std::vector<size_t>{8, 0},
                                              std::vector<size_t>{4, 4, 8}}) {
        const auto [out, any_alive] = run_case(sizes);
        const int mm = int(std::count(out.begin(), out.end(), Outcome::mismatch));
        const int ab = int(std::count(out.begin(), out.end(), Outcome::aborted));
        check(mm == 1 && ab == int(sizes.size()) - 1 && !any_alive,
              "ctl_all_gather byte-count mismatch throws size mismatch and wakes all peers");
    }

    // Overflowing byte count (world * bytes > max_size) fails cleanly and wakes waiting peer.
    {
        const size_t huge = std::numeric_limits<size_t>::max() / 2 + 1;
        const auto [out, any_alive] = run_case({huge, 8});
        const int len_err = int(std::count(out.begin(), out.end(), Outcome::length));
        const int mm = int(std::count(out.begin(), out.end(), Outcome::mismatch));
        const int ab = int(std::count(out.begin(), out.end(), Outcome::aborted));
        check(((len_err == 1 && ab == 1) || (mm == 1 && ab == 1)) && !any_alive,
              "ctl_all_gather size overflow fails cleanly and wakes peer");
    }
}

void run_agree_split_per_rank_fixed_test() {
    using tqllm::HostRoom;
    using tqllm::LayerRange;
    using tqllm::TpComm;

    auto run_agree = [](const std::vector<uint64_t> & cost, const std::vector<uint64_t> & free_b,
                        const std::vector<uint64_t> & fixed_b, const std::vector<uint32_t> & manual = {},
                        const std::vector<HostRoom> & rooms = {},
                        const std::function<bool(uint32_t)> & clean_cut = {}, int max_last_cut = -1) {
        const size_t w = free_b.size();
        auto comms = TpComm::make_inproc(std::vector<int>(w, 0));
        std::vector<std::vector<LayerRange>> out(w);
        auto worker = [&](size_t r) {
            const HostRoom room = r < rooms.size() ? rooms[r] : HostRoom{};
            out[r] = tqllm::agree_split(*comms[r], cost, fixed_b[r], free_b[r], manual, room, clean_cut, max_last_cut);
        };
        std::vector<std::thread> ths;
        for (size_t r = 1; r < w; ++r) ths.emplace_back(worker, r);
        worker(0);
        for (auto & th : ths) th.join();
        for (size_t r = 1; r < w; ++r) {
            const bool same_sz = (out[r].size() == out[0].size());
            check(same_sz, "agree_split: all ranks receive same range count");
            if (same_sz) {
                for (size_t i = 0; i < out[0].size(); ++i)
                    check(out[r][i].lo == out[0][i].lo && out[r][i].hi == out[0][i].hi,
                          "agree_split: all ranks agree on identical layer bounds");
            }
        }
        return tqllm::range_bounds(out[0]);
    };

    constexpr uint64_t G = 1000000000ull;

    // 1. Uniform fixed bytes deduct equally on asymmetric GPUs and match bounds_by_budget directly.
    //    {22G, 12G} - {2G, 2G} = {20G, 10G} -> cut 27 (ignoring fixed would give 40 * 22 / 34 = 25.88 -> 26).
    {
        const std::vector<uint64_t> cost(40, 1u * G);
        const auto got = run_agree(cost, {22u * G, 12u * G}, {2u * G, 2u * G});
        const auto ref = tqllm::bounds_by_budget(cost, {20u * G, 10u * G});
        check(got == ref && got == std::vector<uint32_t>({27}),
              "agree_split: uniform fixed deducts from asymmetric GPUs matching bounds_by_budget");
    }

    // 2. Last-rank-only fixed bytes (e.g. head + DSpark) deduct from last rank's budget instead of biasing shares
    //    when total layer cost is below total net budget (12% elastic headroom or spacious full-VRAM clusters).
    {
        // 3 GPUs: 24 / 34 / 24 GB free; fixed = 2 / 2 / 11 GB -> net budgets = 22 / 32 / 13 GB (total 67 GB).
        // 40 equal layers totaling 53.6 GB (80% of net budget): true proportional shares are 13.1 / 19.1 / 7.8 -> [13, 32].
        // Stuffing 9 GB into cost.back() with gross budgets (22/32/22) would give rank 2 only 7 layers ([14, 33]).
        const std::vector<uint64_t> cost(40, 1340000000ull);
        const auto got = run_agree(cost, {24u * G, 34u * G, 24u * G}, {2u * G, 2u * G, 11u * G});
        check(got == std::vector<uint32_t>({13, 32}),
              "agree_split: per-rank fixed balances 3-GPU asymmetric last-rank footprint");
    }

    // 3. Per-rank fixed with max_last_cut + clean_cut: clamps 32 -> 31, shifts 13 -> 14, and rejects 31 -> 30
    //    because 10 * 1.34 GB = 13.4 GB exceeds rank 2's 13 GB net budget (gross 22 GB would have falsely accepted 30).
    {
        const std::vector<uint64_t> cost(40, 1340000000ull);
        const auto clean = [](uint32_t cut) { return cut == 14 || cut == 30; };
        const auto got = run_agree(cost, {24u * G, 34u * G, 24u * G}, {2u * G, 2u * G, 11u * G}, {}, {}, clean, 31);
        check(got == std::vector<uint32_t>({14, 31}),
              "agree_split: clamps last cut, keeps clean cut 14, and enforces rank-2 net budget against cut 30");
    }

    // 4. Non-clamped asymmetric per-rank fixed (e.g. hybrid Blackwell + RDNA4 scratch): net {22G, 18G} -> {22}
    //    instead of {20} under max(fixed).
    {
        const std::vector<uint64_t> cost(40, 1u * G);
        const auto got = run_agree(cost, {24u * G, 24u * G}, {2u * G, 6u * G});
        check(got == std::vector<uint32_t>({22}),
              "agree_split: non-clamped asymmetric per-rank fixed shifts share proportionally");
    }

    // 5. Tight-rank underflow guard: free_b < fixed_b, free_b == fixed_b, and all-ranks <= fixed_b clamp to 1.
    {
        const std::vector<uint64_t> cost(20, 1u * G);
        check(run_agree(cost, {22u * G, 10u * G}, {2u * G, 12u * G}) == std::vector<uint32_t>({19}),
              "agree_split: free_b < fixed_b clamps budget to 1 without underflow");
        check(run_agree(cost, {22u * G, 10u * G}, {2u * G, 10u * G}) == std::vector<uint32_t>({19}),
              "agree_split: free_b == fixed_b clamps budget to 1 without underflow");
        check(run_agree(cost, {8u * G, 8u * G}, {10u * G, 12u * G}) == std::vector<uint32_t>({10}),
              "agree_split: all ranks free_b <= fixed_b still split cleanly on floor budget 1");
    }

    // 6. Wire-layout sanity for HostRoom fields after Report::fixed_b insertion, plus --split-at passthrough.
    {
        const std::vector<uint64_t> cost(20, 1u * G);
        const std::vector<HostRoom> rooms = {{true, 5u * G, 30u * G, 2u * G}, {}};
        check(run_agree(cost, {24u * G, 24u * G}, {2u * G, 4u * G}, {}, rooms) == std::vector<uint32_t>({5}),
              "agree_split: HostRoom cap applies alongside per-rank fixed_b");
        check(run_agree(cost, {24u * G, 24u * G}, {2u * G, 6u * G}, {7}) == std::vector<uint32_t>({7}),
              "agree_split: --split-at manual bounds pass through unchanged with asymmetric fixed_b");
    }
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::puts("SKIP: tp_comm_inproc needs at least 1 CUDA device");
        return 77;
    }
    run_lockstep_cleanup_test();
    run_shutdown_wakeup_test();
    run_gather_mismatch_test();
    run_agree_split_per_rank_fixed_test();
    run_pair_test({0, 0}, "inproc single-device {0, 0}");
    if (count >= 2) {
        run_pair_test({0, 1}, "inproc multi-gpu {0, 1}");
    }
    if (g_failures) return 1;
    std::puts("tp_comm_inproc: ok");
    return 0;
}
