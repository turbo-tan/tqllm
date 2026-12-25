#pragma once
// tqserve with one slot and no scheduler: the thread that works between two requests (tests/ahead_worker.cpp).
#include "cuda_health.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <iostream>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace tqserve {

// one slot: after a chat reply the engine may prefill the reply as the client will return it (Engine::prefill_ahead).
// It runs here under the generation lock, so a request that arrives first is served first (and cancels it); a
// request that arrives during it waits for the tokens it would prefill itself when the expectation holds.
template <class Model>
struct AheadWorker {
    Model & model;
    std::mutex & generation;
    const std::atomic<int> & running;  // the server's run flag: 0 while it shuts down
    std::mutex m;
    std::condition_variable cv;
    // the expected next prompt, rendered and tokenized on this thread (off the reply's path)
    std::function<std::vector<uint32_t>()> next;
    bool drain = false;
    bool look = false;  // a request ended: run() asks the engine, under the generation lock, whether idle work is left
    int active_requests = 0;  // requests queued on single_slot or running generation: preempt idle slices
    uint64_t posted = 0;  // counts posts: a post or cancel during the rendering makes that rendering stale
    bool stop = false;
    std::thread t;
    AheadWorker(Model & mo, std::mutex & g, const std::atomic<int> & on) : model(mo), generation(g), running(on), t([this] { run(); }) {}
    void shutdown() {
        { std::lock_guard<std::mutex> l(m); stop = true; next = nullptr; drain = false; ++posted; }
        cv.notify_all();
        if (t.joinable()) t.join();
    }
    ~AheadWorker() { shutdown(); }
    void begin_request() {
        std::lock_guard<std::mutex> l(m);
        ++active_requests;
    }
    void end_request() {
        {
            std::lock_guard<std::mutex> l(m);
            if (active_requests > 0) --active_requests;
            if (active_requests > 0) return;
            look = true;
        }
        cv.notify_all();
    }
    void look_for_work() {  // ask the engine once, as after a request
        { std::lock_guard<std::mutex> l(m); look = true; }
        cv.notify_all();
    }
    struct RequestGuard {
        AheadWorker & w;
        bool active;
        RequestGuard(AheadWorker & worker, bool on) : w(worker), active(on) { if (active) w.begin_request(); }
        ~RequestGuard() { if (active) w.end_request(); }
    };
    void post(std::function<std::vector<uint32_t>()> f) {
        bool wake = false;
        {
            std::lock_guard<std::mutex> l(m);
            if (stop || !running.load(std::memory_order_relaxed)) return;
            next = std::move(f);
            drain = true;
            ++posted;
            wake = (active_requests == 0);
        }
        if (wake) cv.notify_all();
    }
    void post_drain() { post(nullptr); }
    void cancel() { std::lock_guard<std::mutex> l(m); next = nullptr; drain = false; ++posted; }
    void run() {
        for (;;) {
            {
                std::unique_lock<std::mutex> l(m);
                cv.wait(l, [&] { return stop || ((drain || look) && active_requests == 0); });
                if (stop) return;
            }
            std::vector<uint32_t> p;
            uint64_t mine = 0;
            try {
                std::function<std::vector<uint32_t>()> f;
                { std::lock_guard<std::mutex> l(m); f = next; mine = posted; }
                if (f) p = f();
            } catch (const std::exception & e) {
                std::cerr << "tqserve: next prompt for the idle prefill: " << e.what() << "\n";
            }
            bool more_idle = false, asked = false;
            {
                std::lock_guard<std::mutex> g(generation);
                {
                    std::lock_guard<std::mutex> l(m);
                    if (posted != mine || active_requests > 0) continue;  // a request came first, or a newer reply was posted
                    asked = drain;
                    next = nullptr;
                    drain = look = false;
                }
                if (!running.load(std::memory_order_relaxed) || context_lost() || !model.available()) continue;
                try {
                    if (asked || model.idle_pending()) {
                        model.select_slot(0);
                        model.drain_idle();
                        more_idle = model.idle_pending();
                    }
                    if (!p.empty() && !model.prefill_ahead(0, p)) (void) check_cuda_context();
                } catch (const std::exception & e) {
                    std::cerr << "tqserve: idle prefill failed: " << e.what() << "\n";
                    (void) check_cuda_context();
                }
            }
            if (more_idle && running.load(std::memory_order_relaxed) && !context_lost()) {
                std::lock_guard<std::mutex> l(m);
                if (!stop && active_requests == 0 && posted == mine) {
                    drain = true;
                }
            }
        }
    }
};

}  // namespace tqserve
