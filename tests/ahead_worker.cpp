// tqserve's worker for the time between two requests (tools/serve/ahead_worker.hpp) on a fake model, no GPU. The two rules
// of Engine::idle_pending / drain_idle (src/engine/engine.hpp): the engine is asked only under the generation lock, and an
// engine that cannot get on says so by idle_pending() == false, so nobody calls it again and again.
#undef TQLLM_WITH_CUDA  // a CUDA build sets it for every file; this test stays without the CUDA runtime
#include "../tools/serve/ahead_worker.hpp"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

using namespace std::chrono_literals;

namespace {
int failures = 0;
void expect(bool ok, const std::string & what) {
    if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++failures; }
}

struct FakeModel {
    std::mutex generation;
    std::atomic<int> slices{0}, unlocked{0}, asked{0}, ahead{0};
    std::atomic<int> left{0};             // slices of work the engine has
    std::atomic<bool> tight{false};       // no memory: a slice gets nothing done, so the engine stops asking for one
    std::atomic<bool> paused{false}, throws{false};
    void locked() {                       // another thread must not be able to take the lock now
        bool got = false;
        std::thread([&] { if ((got = generation.try_lock())) generation.unlock(); }).join();
        if (got) ++unlocked;
    }
    bool idle_pending() { locked(); ++asked; return left > 0 && !paused; }
    void drain_idle() {
        locked();
        ++slices;
        if (throws) throw std::runtime_error("a slice failed");
        if (tight) { paused = true; return; }
        if (left > 0) --left;
    }
    void select_slot(int) { locked(); }
    bool available() { return true; }
    bool prefill_ahead(int, const std::vector<uint32_t> &) { locked(); ++ahead; return true; }
};

template <class F> bool within(F done, std::chrono::milliseconds limit = 5000ms) {
    for (const auto end = std::chrono::steady_clock::now() + limit; std::chrono::steady_clock::now() < end; std::this_thread::sleep_for(1ms))
        if (done()) return true;
    return done();
}
using Worker = tqserve::AheadWorker<FakeModel>;
void request(Worker & w) { Worker::RequestGuard g(w, true); }  // one that never takes the generation lock (400, 404, 405)
}  // namespace

int main() {
    std::atomic<int> running{1};
    {  // a request that never generates still wakes the work that is left, and asks the engine under the lock
        FakeModel m;
        m.left = 3;
        Worker w(m, m.generation, running);
        request(w);
        expect(within([&] { return m.left == 0; }), "the work goes on after a request that did not generate");
        for (int i = 0; i < 50; ++i) request(w);
        expect(within([&] { return m.asked >= 4; }), "the engine is asked");
        w.shutdown();
        expect(m.slices == 3, "a request without idle work left drains nothing");
        expect(m.unlocked == 0, "the engine is asked only under the generation lock");
    }
    {  // while a slice runs (it holds the lock), other requests come and go
        FakeModel m;
        m.left = 200;
        Worker w(m, m.generation, running);
        std::vector<std::thread> t;
        for (int k = 0; k < 4; ++k) t.emplace_back([&] { for (int i = 0; i < 200; ++i) request(w); });
        for (auto & x : t) x.join();
        expect(within([&] { return m.left == 0; }), "all slices run although requests come in between");
        w.shutdown();
        expect(m.unlocked == 0, "requests during a slice do not ask the engine");
    }
    {  // no slice while a request runs; it starts when the request ends
        FakeModel m;
        m.left = 1;
        Worker w(m, m.generation, running);
        {
            Worker::RequestGuard g(w, true);
            w.post_drain();
            std::this_thread::sleep_for(50ms);
            expect(m.slices == 0, "no slice beside a request");
        }
        expect(within([&] { return m.slices == 1; }), "the slice runs after it");
    }
    {  // the engine cannot get on (no memory yet): one try, then silence until the engine has work again
        FakeModel m;
        m.left = 5, m.tight = true;
        Worker w(m, m.generation, running);
        w.post_drain();
        expect(within([&] { return m.slices == 1; }), "one try");
        std::this_thread::sleep_for(100ms);
        const int asked = m.asked;
        std::this_thread::sleep_for(100ms);
        expect(m.slices == 1 && m.asked == asked, "an engine that says no is left alone");
        m.tight = false, m.paused = false;
        request(w);
        expect(within([&] { return m.left == 0; }), "the work goes on when it can");
    }
    {  // a slice that throws is not repeated before the next request
        FakeModel m;
        m.left = 5, m.throws = true;
        Worker w(m, m.generation, running);
        w.post_drain();
        expect(within([&] { return m.slices == 1; }), "one slice");
        std::this_thread::sleep_for(100ms);
        expect(m.slices == 1, "a failed slice is not repeated at once");
        request(w);
        expect(within([&] { return m.slices == 2; }), "the next request gives it another try");
    }
    {  // the prompt a client will send next, and a cancel
        FakeModel m;
        Worker w(m, m.generation, running);
        w.post([] { return std::vector<uint32_t>{1, 2}; });
        expect(within([&] { return m.ahead == 1; }), "the next prompt is read ahead");
        {
            Worker::RequestGuard g(w, true);
            w.post([] { return std::vector<uint32_t>{3}; });
            w.cancel();
        }
        std::this_thread::sleep_for(50ms);
        expect(m.ahead == 1, "a cancelled prompt is not read");
    }
    std::printf("ahead_worker: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
