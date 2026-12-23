// core/host_staging.hpp on a real device: a fence says when a copy is over, a block is never handed out or freed while a
// copy still uses it, and StripedCopy moves every byte both ways.
#include "core/host_staging.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <thread>
#include <vector>

using namespace tqllm;

static int failed = 0;
#define EXPECT(cond) do { if (!(cond)) { std::printf("FAIL line %d: %s\n", __LINE__, #cond); failed = 1; } } while (0)

// A stream whose queued work stands still until open(): what is recorded behind it is certainly unfinished.
struct Gate {
    cudaStream_t s = nullptr;
    std::atomic<bool> is_open{false};
    Gate() { staging_check(cudaStreamCreate(&s), "stream"); }
    ~Gate() { open(); (void)cudaStreamSynchronize(s); (void)cudaStreamDestroy(s); }
    void close() {
        is_open = false;
        staging_check(cudaLaunchHostFunc(s, [](void * g) {
            while (!static_cast<Gate *>(g)->is_open.load()) std::this_thread::sleep_for(std::chrono::microseconds(50));
        }, this), "gate");
    }
    void open() { is_open = true; }
    // opens after a while, for calls that must block until then; join() the result
    std::thread open_later() { return std::thread([this] { std::this_thread::sleep_for(std::chrono::milliseconds(30)); open(); }); }
};

static void fences() {
    Gate g;
    CopyFence f;
    f.wait("unused"); f.before(g.s, "unused");
    EXPECT(f.done("unused") && !f.busy());

    g.close();
    f.record(g.s, "record");
    EXPECT(f.busy() && !f.done("query"));
    g.open();
    f.wait("wait");
    EXPECT(!f.busy() && f.done("query"));

    g.close();
    f.record(g.s, "record");
    int polls = 0;
    f.wait("poll", [&] { if (++polls == 3) g.open(); });
    EXPECT(polls >= 3 && !f.busy());

    g.close();
    f.record(g.s, "record");
    auto t = g.open_later();
    f.wait("no poll", std::function<void()>{});
    EXPECT(g.is_open && !f.busy());
    t.join();

    // moving keeps the pending state, and moving over a busy fence waits for it
    g.close();
    f.record(g.s, "record");
    CopyFence moved(std::move(f));
    EXPECT(moved.busy() && !f.busy());
    t = g.open_later();
    moved = CopyFence{};
    EXPECT(g.is_open && !moved.busy());
    t.join();

    // a second stream waits for the first; the host does not
    Gate other;
    g.close();
    f.record(g.s, "record");
    f.before(other.s, "before");
    EXPECT(cudaStreamQuery(other.s) == cudaErrorNotReady);
    g.open();
    EXPECT(cudaStreamSynchronize(other.s) == cudaSuccess);
}

static void blocks() {
    PinnedArray<int> a;
    int * p = a.reserve(100, "reserve");
    EXPECT(a.size() == 100 && a.bytes() == 100 * sizeof(int) && a.reserve(50, "smaller") == p && a.size() == 100);
    EXPECT(a.try_reserve(5000) && a.size() == 5000);
    PinnedArray<int> b(std::move(a));
    EXPECT(!a && a.size() == 0 && b.size() == 5000);

    Gate g;
    int * dev = nullptr;
    const size_t n = 4096;
    staging_check(cudaMalloc(&dev, n * sizeof(int)), "device");
    auto check_dev = [&](int want) {
        std::vector<int> got(n);
        staging_check(cudaStreamSynchronize(g.s), "sync");
        staging_check(cudaMemcpy(got.data(), dev, n * sizeof(int), cudaMemcpyDeviceToHost), "read");
        bool same = true;
        for (int v : got) same &= v == want;
        return same;
    };
    auto send = [&](StagedBlock<int> & st, int value) {  // queued behind the gate
        int * h = st.take(n, "take");
        std::fill(h, h + n, value);
        g.close();
        staging_check(cudaMemcpyAsync(dev, h, n * sizeof(int), cudaMemcpyHostToDevice, g.s), "copy");
        st.copied.record(g.s, "record");
    };
    {   // new contents only once the last copy is done, the same block or a larger one
        StagedBlock<int> st;
        send(st, 1);
        auto t = g.open_later();
        int * h = st.take(2 * n, "take again");
        EXPECT(g.is_open);
        std::fill(h, h + 2 * n, 9);
        t.join();
        EXPECT(check_dev(1));

        // replaced while its copy runs: the old memory lives until the copy is over
        send(st, 2);
        t = g.open_later();
        st = StagedBlock<int>{};
        EXPECT(g.is_open && !st.host);
        t.join();
        EXPECT(check_dev(2));
    }
    {   // take_on: a block that is large enough comes back while its copy runs, and the stream waits for it
        StagedBlock<int> st;
        send(st, 4);
        Gate other;
        int * h = st.host.data();
        EXPECT(st.take_on(n, other.s, "take on") == h && !g.is_open && st.copied.busy());
        EXPECT(cudaStreamQuery(other.s) == cudaErrorNotReady);
        auto t = g.open_later();
        EXPECT(st.take_on(2 * n, other.s, "grow on") && g.is_open);  // a larger one: the old memory's copy must be over
        t.join();
        EXPECT(check_dev(4));

        EXPECT(st.copied.created());
        st.reset();  // memory and event: the event belongs to the device that is current now
        EXPECT(!st.host && !st.copied.created());
    }
    {   // try_take_all: when a larger set does not fit, the old one stays as it was
        std::array<StagedBlock<int>, 2> set;
        EXPECT(try_take_all(set, n) && set[0].host.size() == n && set[1].copied.created());
        int * p0 = set[0].host.data(), * p1 = set[1].host.data();
        EXPECT(!try_take_all(set, size_t(1) << 46));
        EXPECT(set[0].host.data() == p0 && set[1].host.data() == p1 && set[1].host.size() == n);
        EXPECT(try_take_all(set, n / 2) && set[0].host.data() == p0);
        EXPECT(try_take_all(set, 2 * n) && set[0].host.size() == 2 * n && set[1].host.size() == 2 * n);
    }
    std::thread t;
    {   // destroyed while its copy runs
        StagedBlock<int> st;
        send(st, 3);
        t = g.open_later();
    }
    EXPECT(g.is_open);
    t.join();
    EXPECT(check_dev(3));
    (void)cudaFree(dev);
}

static void striped() {
    cudaStream_t s = nullptr;
    staging_check(cudaStreamCreate(&s), "stream");
    const size_t slot = 1000;
    StripedCopy c;
    EXPECT(!c);
    c.init(slot, "init");
    EXPECT(c && c.slot_bytes() == slot);
    for (size_t n : {size_t(0), size_t(1), slot - 1, slot, slot + 1, 2 * slot, 7 * slot + 13}) {
        std::vector<uint8_t> in(n), out(n + 1, 0xAB);
        for (size_t i = 0; i < n; ++i) in[i] = uint8_t(i * 31 + i / 251);
        const auto want = in;
        void * dev = nullptr;
        staging_check(cudaMalloc(&dev, n + 1), "device");
        c.upload(dev, in.data(), n, s, "up");
        std::fill(in.begin(), in.end(), uint8_t(0));  // the source may change at once
        c.download(out.data(), dev, n, s, "down");
        EXPECT(std::equal(want.begin(), want.end(), out.begin()) && out[n] == 0xAB);
        size_t moved = 0;
        c.download(out.data(), dev, n, s, "down", [&](char * to, const char * from, size_t k) { std::memcpy(to, from, k); moved += k; });
        EXPECT(moved == n && std::equal(want.begin(), want.end(), out.begin()));
        (void)cudaFree(dev);
    }
    c.reset();
    EXPECT(!c);
    (void)cudaStreamDestroy(s);
}

int main() {
    try { fences(); blocks(); striped(); }
    catch (const std::exception & e) { std::printf("FAIL: %s\n", e.what()); return 1; }
    if (!failed) std::puts("host staging: ok");
    return failed;
}
