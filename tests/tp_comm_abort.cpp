// CPU-only NCCL teardown test using real src/core/tp_comm.cpp + src/core/ctl_star.cpp over loopback sockets
// and tests/fake_nccl/nccl.h (where ncclCommDestroy blocks until all ranks enter it, while ncclCommAbort returns
// immediately).
#include "ctl_star.hpp"
#include "test_port.hpp"
#include "tp_comm_internal.hpp"

#include <nccl.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

int g_failures = 0;

void check(bool ok, const std::string & what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

struct Pair {
    std::unique_ptr<tqllm::TpComm::Transport> t[2];
};

Pair make_pair(int port) {
    std::unique_ptr<tqllm::CtlStar> ctl[2];
    std::thread th0([&] {
        std::vector<char> blob;
        ctl[0] = std::make_unique<tqllm::CtlStar>(0, 2, "127.0.0.1", port, blob, "test/tp");
    });
    std::thread th1([&] {
        std::vector<char> blob;
        ctl[1] = std::make_unique<tqllm::CtlStar>(1, 2, "127.0.0.1", port, blob, "test/tp");
    });
    th0.join();
    th1.join();
    Pair p;
    std::thread nt0([&] { p.t[0] = tqllm::make_nccl_transport(0, 2, std::move(ctl[0])); });
    std::thread nt1([&] { p.t[1] = tqllm::make_nccl_transport(1, 2, std::move(ctl[1])); });
    nt0.join();
    nt1.join();
    return p;
}

template <class Fn>
bool run_with_watchdog(std::chrono::milliseconds limit, Fn && fn) {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool timed_out = false;
    std::thread watcher([&] {
        std::unique_lock<std::mutex> lk(mu);
        if (!cv.wait_for(lk, limit, [&] { return done; })) {
            timed_out = true;
            tqllm_fake_nccl::state().cancel_all();
        }
    });
    fn();
    {
        std::lock_guard<std::mutex> lk(mu);
        done = true;
    }
    cv.notify_all();
    watcher.join();
    return !timed_out;
}

void case_throw_while_peer_waits() {
    tqllm_fake_nccl::state().reset();
    auto & st = tqllm_fake_nccl::state();
    const int port = tqllm::test_port();
    std::atomic<bool> r1_threw{false};
    std::atomic<bool> r0_caught{false};
    const bool finished = run_with_watchdog(std::chrono::milliseconds(3000), [&] {
        auto p = make_pair(port);
        std::thread r1([&] {
            try {
                uint32_t mine = 1;
                uint32_t all[2] = {};
                p.t[1]->ctl_all_gather(&mine, all, sizeof mine);
            } catch (...) {
                r1_threw = true;
            }
            p.t[1].reset();
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        try {
            auto hold = std::move(p.t[0]);
            (void)hold;
            throw std::runtime_error("out of memory: GPU card has too little free memory");
        } catch (const std::exception &) {
            r0_caught = true;
        }
        r1.join();
    });
    check(finished, "case 1 (rank 0 throws OOM while rank 1 waits): finished before watchdog timeout");
    check(r0_caught.load(), "case 1: rank 0 caught OOM exception");
    check(r1_threw.load(), "case 1: rank 1 woke from ctl_all_gather with an exception");
    check(st.destroy_timed_out.load() == 0, "case 1: no ncclCommDestroy deadlock");
    check(st.destroy_calls.load() == 0, "case 1: destroy_calls == 0 (got " + std::to_string(st.destroy_calls.load()) + ")");
    check(st.abort_calls.load() == 2, "case 1: abort_calls == 2 (got " + std::to_string(st.abort_calls.load()) + ")");
    check(st.double_free_or_abort.load() == 0, "case 1: no double abort/destroy");
}

void case_drop_without_clean_stop() {
    tqllm_fake_nccl::state().reset();
    auto & st = tqllm_fake_nccl::state();
    const int port = tqllm::test_port();
    std::atomic<bool> r1_threw{false};
    const bool finished = run_with_watchdog(std::chrono::milliseconds(3000), [&] {
        auto p = make_pair(port);
        std::thread r1([&] {
            try {
                uint32_t x = 0;
                p.t[1]->ctl_recv(&x, sizeof x);
            } catch (...) {
                r1_threw = true;
            }
            p.t[1].reset();
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        // Exit scope normally (uncaught_exceptions == 0) without calling mark_clean_stop().
        p.t[0].reset();
        r1.join();
    });
    check(finished, "case 2 (rank 0 drops without mark_clean_stop): finished before watchdog timeout");
    check(r1_threw.load(), "case 2: rank 1 woke from ctl_recv with an exception");
    check(st.destroy_calls.load() == 0, "case 2: destroy_calls == 0 (got " + std::to_string(st.destroy_calls.load()) + ")");
    check(st.abort_calls.load() == 2, "case 2: abort_calls == 2 (got " + std::to_string(st.abort_calls.load()) + ")");
    check(st.double_free_or_abort.load() == 0, "case 2: no double abort/destroy");
}

void case_explicit_shutdown_once() {
    tqllm_fake_nccl::state().reset();
    auto & st = tqllm_fake_nccl::state();
    const int port = tqllm::test_port();
    std::atomic<bool> r1_threw{false};
    const bool finished = run_with_watchdog(std::chrono::milliseconds(3000), [&] {
        auto p = make_pair(port);
        std::thread r1([&] {
            try {
                uint32_t x = 0;
                p.t[1]->ctl_recv(&x, sizeof x);
            } catch (...) {
                r1_threw = true;
            }
            p.t[1]->shutdown();
            p.t[1].reset();
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        p.t[0]->shutdown();
        p.t[0]->shutdown();
        p.t[0].reset();
        r1.join();
    });
    check(finished, "case 3 (explicit shutdown): finished before watchdog timeout");
    check(r1_threw.load(), "case 3: rank 1 woke from ctl_recv");
    check(st.destroy_calls.load() == 0, "case 3: destroy_calls == 0");
    check(st.abort_calls.load() == 2, "case 3: abort_calls == 2 (at most once per rank, got " +
                                            std::to_string(st.abort_calls.load()) + ")");
    check(st.double_free_or_abort.load() == 0, "case 3: no double abort/destroy");
}

void case_clean_stop_uses_destroy() {
    tqllm_fake_nccl::state().reset();
    auto & st = tqllm_fake_nccl::state();
    const int port = tqllm::test_port();
    const bool finished = run_with_watchdog(std::chrono::milliseconds(3000), [&] {
        auto p = make_pair(port);
        uint32_t all[2] = {};
        std::thread r1([&] {
            uint32_t mine = 1;
            p.t[1]->ctl_all_gather(&mine, all, sizeof mine);
            p.t[1]->mark_clean_stop();
            p.t[1].reset();
        });
        uint32_t mine = 0;
        uint32_t all0[2] = {};
        p.t[0]->ctl_all_gather(&mine, all0, sizeof mine);
        p.t[0]->mark_clean_stop();
        p.t[0].reset();
        r1.join();
    });
    check(finished, "case 4 (clean stop): both ranks entered ncclCommDestroy cleanly");
    check(st.destroy_timed_out.load() == 0, "case 4: no destroy timeout");
    check(st.destroy_calls.load() == 2, "case 4: destroy_calls == 2 (got " + std::to_string(st.destroy_calls.load()) + ")");
    check(st.abort_calls.load() == 0, "case 4: abort_calls == 0 (got " + std::to_string(st.abort_calls.load()) + ")");
    check(st.double_free_or_abort.load() == 0, "case 4: no double abort/destroy");
}

void case_clean_rank_and_dead_peer() {
    tqllm_fake_nccl::state().reset();
    auto & st = tqllm_fake_nccl::state();
    const int port = tqllm::test_port();
    const bool finished = run_with_watchdog(std::chrono::milliseconds(3000), [&] {
        auto p = make_pair(port);
        // Rank 0 marks clean stop and starts tearing down immediately; rank 1 dies 20 ms later
        // without marking clean stop (while rank 0 is already stopping).
        std::thread r1([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            p.t[1].reset();
        });
        p.t[0]->mark_clean_stop();
        p.t[0].reset();
        r1.join();
    });
    check(finished, "case 5 (clean rank + dead peer): finished before watchdog timeout");
    check(st.destroy_timed_out.load() == 0, "case 5: no ncclCommDestroy deadlock");
    check(st.destroy_calls.load() == 0, "case 5: destroy_calls == 0 (got " + std::to_string(st.destroy_calls.load()) + ")");
    check(st.abort_calls.load() == 2, "case 5: abort_calls == 2 (got " + std::to_string(st.abort_calls.load()) + ")");
    check(st.double_free_or_abort.load() == 0, "case 5: no double abort/destroy");
}

void case_hung_collective_wakes_on_abort() {
    tqllm_fake_nccl::state().reset();
    auto & st = tqllm_fake_nccl::state();
    st.block_all_reduce_until_abort.store(true);
    const int port = tqllm::test_port();
    std::atomic<bool> r0_threw{false};
    const bool finished = run_with_watchdog(std::chrono::milliseconds(3000), [&] {
        auto p = make_pair(port);
        std::thread r0([&] {
            try {
                float x = 0.f;
                p.t[0]->all_reduce_sum(&x, 1, nullptr);
            } catch (...) {
                r0_threw = true;
            }
            p.t[0].reset();
        });
        // Wait until rank 0 is actually blocked inside fake ncclAllReduce.
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
        while (!st.all_reduce_entered.load() && std::chrono::steady_clock::now() < wait_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        check(st.all_reduce_entered.load(), "case 6: rank 0 entered blocking ncclAllReduce");
        // Drop rank 1 so rank 0's watchdog fires ncclCommAbort while rank 0 is inside ncclAllReduce.
        p.t[1].reset();
        r0.join();
    });
    check(finished, "case 6 (hung collective wakes on abort): finished before watchdog timeout");
    check(r0_threw.load(), "case 6: rank 0 exited ncclAllReduce with an error");
    check(st.destroy_calls.load() == 0, "case 6: destroy_calls == 0 (got " + std::to_string(st.destroy_calls.load()) + ")");
    check(st.abort_calls.load() == 2, "case 6: abort_calls == 2 (got " + std::to_string(st.abort_calls.load()) + ")");
    check(st.double_free_or_abort.load() == 0, "case 6: no double abort/destroy");
}

void case_delayed_clean_stop() {
    tqllm_fake_nccl::state().reset();
    auto & st = tqllm_fake_nccl::state();
    const int port = tqllm::test_port();
    const bool finished = run_with_watchdog(std::chrono::milliseconds(7000), [&] {
        auto p = make_pair(port);
        p.t[0]->mark_clean_stop();
        p.t[1]->mark_clean_stop();
        std::thread r1([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(3000));
            p.t[1].reset();
        });
        p.t[0].reset();
        r1.join();
    });
    check(finished, "case 7 (delayed clean stop 3 s): finished before watchdog timeout");
    check(st.destroy_timed_out.load() == 0, "case 7: no ncclCommDestroy deadlock");
    check(st.destroy_calls.load() == 2, "case 7: destroy_calls == 2 (got " + std::to_string(st.destroy_calls.load()) + ")");
    check(st.abort_calls.load() == 0, "case 7: abort_calls == 0 (got " + std::to_string(st.abort_calls.load()) + ")");
    check(st.double_free_or_abort.load() == 0, "case 7: no double abort/destroy");
}

void case_same_process_fast_destroy_no_abort_race() {
    for (int iter = 0; iter < 10; ++iter) {
        tqllm_fake_nccl::state().reset();
        auto & st = tqllm_fake_nccl::state();
        st.same_process_reclaim.store(true);
        const int port = tqllm::test_port();
        const bool finished = run_with_watchdog(std::chrono::milliseconds(4000), [&] {
            auto p = make_pair(port);
            p.t[0]->mark_clean_stop();
            p.t[1]->mark_clean_stop();
            std::thread r1([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                p.t[1].reset();
            });
            p.t[0].reset();
            r1.join();
        });
        const std::string label = "case 8 (same-process fast destroy iter " + std::to_string(iter) + ")";
        check(finished, label + ": finished before watchdog timeout");
        check(st.destroy_timed_out.load() == 0, label + ": no mixed destroy/abort deadlock");
        check(st.destroy_calls.load() == 2, label + ": destroy_calls == 2 (got " + std::to_string(st.destroy_calls.load()) + ")");
        check(st.abort_calls.load() == 0, label + ": abort_calls == 0 (got " + std::to_string(st.abort_calls.load()) + ")");
        check(st.double_free_or_abort.load() == 0, label + ": no double abort/destroy");
        if (!finished || st.abort_calls.load() != 0) break;
    }
}

void case_hung_abort_does_not_block_destructor() {
    tqllm_fake_nccl::state().reset();
    auto & st = tqllm_fake_nccl::state();
    st.block_abort_until_cancelled.store(true);
    const int port = tqllm::test_port();
    const auto t0 = std::chrono::steady_clock::now();
    const bool finished = run_with_watchdog(std::chrono::milliseconds(5000), [&] {
        auto p = make_pair(port);
        std::thread r1([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            p.t[1].reset();
        });
        p.t[0].reset();
        r1.join();
    });
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(finished, "case 9 (hung ncclCommAbort): destructors returned before 5 s watchdog (took " + std::to_string(ms) + " ms)");
    check(st.abort_calls.load() == 2, "case 9: abort_calls == 2 (got " + std::to_string(st.abort_calls.load()) + ")");
    check(st.destroy_calls.load() == 0, "case 9: destroy_calls == 0 (got " + std::to_string(st.destroy_calls.load()) + ")");
    st.cancel_all();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
    while (st.abort_exited.load() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(st.abort_exited.load() == 2, "case 9: detached fake abort threads exited cleanly");
}

void case_sequential_destroy_same_thread() {
    for (int first : {0, 1}) {
        const int second = 1 - first;
        tqllm_fake_nccl::state().reset();
        auto & st = tqllm_fake_nccl::state();
        const int port = tqllm::test_port();
        const auto t0 = std::chrono::steady_clock::now();
        const bool finished = run_with_watchdog(std::chrono::milliseconds(8000), [&] {
            auto p = make_pair(port);
            p.t[0]->mark_clean_stop();
            p.t[1]->mark_clean_stop();
            p.t[first].reset();
            p.t[second].reset();
        });
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        const std::string label = "case 10 (sequential destroy " + std::to_string(first) + " then " + std::to_string(second) + ")";
        check(finished, label + ": finished before watchdog timeout");
        check(ms < 8000, label + ": took " + std::to_string(ms) + " ms (< 8000 ms)");
        check(st.destroy_timed_out.load() == 0, label + ": no ncclCommDestroy deadlock");
        check(st.destroy_calls.load() == 0, label + ": destroy_calls == 0 (got " + std::to_string(st.destroy_calls.load()) + ")");
        check(st.abort_calls.load() == 2, label + ": abort_calls == 2 (got " + std::to_string(st.abort_calls.load()) + ")");
        check(st.double_free_or_abort.load() == 0, label + ": no double abort/destroy");
    }
}

void case_peer_dies_after_barrier_before_destroy() {
    for (int surv : {0, 1}) {
        const int dead = 1 - surv;
        tqllm_fake_nccl::state().reset();
        auto & st = tqllm_fake_nccl::state();
        const int port = tqllm::test_port();
        std::atomic<bool> peer_barrier_ok{false};
        const bool finished = run_with_watchdog(std::chrono::milliseconds(3000), [&] {
            std::unique_ptr<tqllm::CtlStar> ctl[2];
            std::thread c0([&] {
                std::vector<char> blob;
                ctl[0] = std::make_unique<tqllm::CtlStar>(0, 2, "127.0.0.1", port, blob, "test/tp");
            });
            std::thread c1([&] {
                std::vector<char> blob;
                ctl[1] = std::make_unique<tqllm::CtlStar>(1, 2, "127.0.0.1", port, blob, "test/tp");
            });
            c0.join();
            c1.join();

            std::unique_ptr<tqllm::TpComm::Transport> surv_t;
            std::thread ts([&] { surv_t = tqllm::make_nccl_transport(surv, 2, std::move(ctl[surv])); });
            std::thread td([&] {
                ncclUniqueId id{};
                if (dead == 0) {
                    ncclGetUniqueId(&id);
                    ctl[dead]->fan_out(&id, sizeof id);
                } else {
                    ctl[dead]->recv(0, &id, sizeof id);
                }
                const uint8_t ack = 1;
                uint8_t all_ack[2] = {};
                ctl[dead]->all_gather(&ack, all_ack, sizeof ack);
                ncclComm_t peer_comm = nullptr;
                ncclCommInitRank(&peer_comm, 2, id, dead);
                peer_barrier_ok.store(ctl[dead]->wait_clean_barrier(1, 5000));
                const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
                while (st.destroy_calls.load() < 1 && std::chrono::steady_clock::now() < wait_deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                // Drop the peer control socket without calling ncclCommDestroy(peer_comm).
                ctl[dead].reset();
            });
            ts.join();
            surv_t->mark_clean_stop();
            surv_t.reset();
            td.join();
        });
        const std::string label = "case 11 (peer " + std::to_string(dead) + " dies after barrier, surviving " +
                                  std::to_string(surv) + ")";
        check(peer_barrier_ok.load(), label + ": peer completed clean-stop barrier byte 1");
        check(finished, label + ": finished before 3 s watchdog timeout");
        check(st.destroy_timed_out.load() == 0, label + ": no ncclCommDestroy timeout before cancel");
        check(st.destroy_calls.load() == 1, label + ": destroy_calls == 1 (got " + std::to_string(st.destroy_calls.load()) + ")");
        check(st.abort_calls.load() == 0, label + ": abort_calls == 0 (got " + std::to_string(st.abort_calls.load()) + ")");
        check(st.double_free_or_abort.load() == 0, label + ": no double abort/destroy");
        st.cancel_all();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
        while (st.destroy_exited.load() < 1 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        check(st.destroy_exited.load() == 1, label + ": detached fake destroy thread exited cleanly");
    }
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "sequential") {
        case_sequential_destroy_same_thread();
    } else if (argc == 2 && std::string(argv[1]) == "peer-dies") {
        case_peer_dies_after_barrier_before_destroy();
    } else {
        case_throw_while_peer_waits();
        case_drop_without_clean_stop();
        case_explicit_shutdown_once();
        case_clean_stop_uses_destroy();
        case_clean_rank_and_dead_peer();
        case_hung_collective_wakes_on_abort();
        case_delayed_clean_stop();
        case_same_process_fast_destroy_no_abort_race();
        case_hung_abort_does_not_block_destructor();
        case_sequential_destroy_same_thread();
        case_peer_dies_after_barrier_before_destroy();
    }
    std::puts(g_failures ? "tp_comm_abort: FAIL" : "tp_comm_abort: OK");
    return g_failures ? 1 : 0;
}
