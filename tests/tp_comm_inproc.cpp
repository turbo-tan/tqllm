// In-process TpComm (src/core/tp_comm_inproc.cpp) and LockstepEngine cleanup tests.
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
    run_pair_test({0, 0}, "inproc single-device {0, 0}");
    if (count >= 2) {
        run_pair_test({0, 1}, "inproc multi-gpu {0, 1}");
    }
    if (g_failures) return 1;
    std::puts("tp_comm_inproc: ok");
    return 0;
}
