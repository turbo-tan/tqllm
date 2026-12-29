// CPU test for agree_split_drafts() (issue #615): --split layer --np > 1 must agree on spec_advance() draft length
// across ranks with asymmetric expert residency without guarding the collective on rank-local residency.
#include "decode_rules.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>

using namespace tqllm::flashnext;

static int fails = 0;
static void check(bool ok, const char * what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++fails;
}

struct PairResult {
    int out[2]{};
    int calls[2]{};
    bool timeout = false;
};

// Runs two ranks concurrently through agree_split_drafts() with a real synchronized min_all collective
// (bounded wait so an asymmetric collective entry fails cleanly instead of hanging).
static PairResult run_pair(bool split, bool head_only, const int req[2], int base_drafts,
                           const LiveDraftWindow live[2], const bool resident[2]) {
    PairResult r{};
    std::mutex mu;
    std::condition_variable cv;
    int vals[2]{};
    int arrived = 0;
    int reduced = 0;
    int epoch = 0;

    auto worker = [&](int rank) {
        r.out[rank] = agree_split_drafts(split, head_only, req[rank], base_drafts, live[rank], resident[rank],
                                         [&](int & v) {
                                             std::unique_lock<std::mutex> lk(mu);
                                             ++r.calls[rank];
                                             const int my_epoch = epoch;
                                             vals[rank] = v;
                                             if (++arrived == 2) {
                                                 reduced = std::min(vals[0], vals[1]);
                                                 arrived = 0;
                                                 ++epoch;
                                                 cv.notify_all();
                                                 v = reduced;
                                                 return;
                                             }
                                             if (!cv.wait_for(lk, std::chrono::milliseconds(200),
                                                              [&] { return epoch != my_epoch; })) {
                                                 r.timeout = true;
                                                 return;
                                             }
                                             v = reduced;
                                         });
    };

    std::thread t0(worker, 0);
    std::thread t1(worker, 1);
    t0.join();
    t1.join();
    return r;
}

int main() {
    LiveDraftWindow warm_clean, warm_high, warm_mid;
    for (int i = 0; i < 3; ++i) {
        warm_clean.observe(0);
        warm_high.observe(128);
        warm_mid.observe(72);
    }

    const int no_req[2]{0, 0};

    // Asymmetric residency: rank 0 holds every expert (resident=true), rank 1 spills with miss EMA > 16.
    {
        const LiveDraftWindow live[2]{warm_clean, warm_high};
        const bool resident[2]{true, false};
        const PairResult r = run_pair(/*split=*/true, /*head_only=*/false, no_req, 5, live, resident);
        check(!r.timeout && r.calls[0] == 1 && r.calls[1] == 1, "split !head_only invokes min_all on both ranks");
        check(r.out[0] == 2 && r.out[1] == 2, "asymmetric residency agrees on rank 1 trimmed window (2)");
    }

    // Reverse asymmetry: rank 0 spills while rank 1 stays fully resident.
    {
        const LiveDraftWindow live[2]{warm_high, warm_clean};
        const bool resident[2]{false, true};
        const PairResult r = run_pair(true, false, no_req, 5, live, resident);
        check(!r.timeout && r.calls[0] == 1 && r.calls[1] == 1, "reverse asymmetry invokes min_all on both ranks");
        check(r.out[0] == 2 && r.out[1] == 2, "reverse asymmetry agrees on rank 0 trimmed window (2)");
    }

    // Mid-range miss EMA (> kLiveDraftMissLow and < kLiveDraftMissHigh) also agrees on the reduced window.
    {
        const LiveDraftWindow live[2]{warm_clean, warm_mid};
        const bool resident[2]{true, false};
        const int want = live_draft_window(5, warm_mid.ema_misses, false);
        const PairResult r = run_pair(true, false, no_req, 5, live, resident);
        check(want < 5 && want > 2, "mid-range miss EMA produces intermediate window");
        check(!r.timeout && r.calls[0] == 1 && r.calls[1] == 1, "mid-range asymmetry invokes min_all on both ranks");
        check(r.out[0] == want && r.out[1] == want, "mid-range asymmetry agrees on intermediate window");
    }

    // Explicit req_drafts still enters min_all unconditionally under split && !head_only.
    {
        const LiveDraftWindow live[2]{warm_clean, warm_high};
        const bool resident[2]{true, false};
        const int req[2]{4, 0};
        const PairResult r = run_pair(true, false, req, 5, live, resident);
        check(!r.timeout && r.calls[0] == 1 && r.calls[1] == 1, "req_drafts does not guard min_all");
        check(r.out[0] == 2 && r.out[1] == 2, "req_drafts mismatch still agrees on minimum");
    }

    // head_only (--split layer --np 1) skips the extra collective; only the last rank drafts and broadcasts dr.
    {
        const LiveDraftWindow live[2]{warm_clean, warm_high};
        const bool resident[2]{true, false};
        const PairResult r = run_pair(true, true, no_req, 5, live, resident);
        check(!r.timeout && r.calls[0] == 0 && r.calls[1] == 0, "head_only skips min_all");
        check(r.out[0] == 5 && r.out[1] == 2, "head_only keeps rank-local window");
    }

    // Non-split single-GPU run never invokes min_all.
    {
        int calls = 0;
        const int out = agree_split_drafts(false, false, 0, 5, warm_high, false, [&](int &) { ++calls; });
        check(calls == 0 && out == 2, "non-split skips min_all and keeps local window");
    }

    if (fails) return 1;
    std::printf("split-draft-len: ok\n");
    return 0;
}
