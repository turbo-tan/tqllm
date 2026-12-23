#pragma once
// TQLLM_DEBUG=dfcyc[:sync]: per-cycle host timing of the greedy DFlash2 draft-ahead loop (Q4DraftAhead::step).
// Phases (host wall time, summed over a request): draft = wait for the queued draft (only with :sync, which evals the
// draft at step entry so verify timing excludes it; timing aid, changes the overlap), build = verify graph build
// (includes any host waits inside forward, e.g. PLE token readback), wait = eval of the verify argmax, host = tree walk
// plus next inject/draft submit, accept = KV/state rollback submit, gap = time between steps (emit, scheduler).
// Prints one QWEN4_DFCYC line per request from spec_finish.
#include "debug.hpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>

namespace tqllm {

struct Qwen4DfCycleProf {
    using Clock = std::chrono::steady_clock;
    enum Phase { kDraft, kBuild, kWait, kHost, kAccept, kGap, kPhases };
    static bool on() {
        static const bool v = debug_on("dfcyc");
        return v;
    }
    static bool sync() {
        static const bool v = on() && std::string(debug_cstr("dfcyc")) == "sync";
        return v;
    }
    std::array<double, kPhases> us{};
    std::array<uint64_t, 16> acc_hist{};  // accepted drafted tokens per cycle (0..15)
    uint64_t rows = 0, copied = 0;  // verified rows, and those from the copy chain
    double expected = 0;            // tokens the step plans promised
    uint64_t cycles = 0, emitted = 0;
    Clock::time_point mark{}, last_end{};
    bool have_end = false;

    void reset() { *this = Qwen4DfCycleProf{}; }
    void begin() {
        mark = Clock::now();
        if (have_end) us[kGap] += std::chrono::duration<double, std::micro>(mark - last_end).count();
    }
    void lap(Phase p) {
        const auto now = Clock::now();
        us[size_t(p)] += std::chrono::duration<double, std::micro>(now - mark).count();
        mark = now;
    }
    void end(int nodes, int accepted, double plan = 0.0, int copy_rows = 0) {
        lap(kAccept);
        last_end = mark;
        have_end = true;
        ++cycles;
        emitted += uint64_t(accepted + 1);
        ++acc_hist[size_t(accepted < 0 ? 0 : (accepted > 15 ? 15 : accepted))];
        rows += uint64_t(nodes);
        copied += uint64_t(copy_rows);
        expected += plan;
    }
    void report(uint64_t out_tokens, double decode_us) const {
        if (!on() || cycles == 0) return;
        const double c = double(cycles);
        double step_us = 0;
        for (int i = 0; i < kGap; ++i) step_us += us[size_t(i)];
        std::fprintf(stderr,
                     "QWEN4_DFCYC cycles=%llu emitted=%llu out=%llu decode=%.1fms ms/tok=%.3f ms/cycle=%.3f "
                     "tok/cycle=%.3f | per cycle ms: draft=%.3f build=%.3f wait=%.3f host=%.3f accept=%.3f gap=%.3f | acc=",
                     (unsigned long long)cycles, (unsigned long long)emitted, (unsigned long long)out_tokens,
                     decode_us / 1e3, out_tokens ? decode_us / 1e3 / double(out_tokens) : 0.0, (step_us + us[kGap]) / 1e3 / c,
                     double(emitted) / c, us[kDraft] / 1e3 / c, us[kBuild] / 1e3 / c, us[kWait] / 1e3 / c,
                     us[kHost] / 1e3 / c, us[kAccept] / 1e3 / c, us[kGap] / 1e3 / c);
        for (size_t i = 0; i < acc_hist.size(); ++i)
            std::fprintf(stderr, "%s%llu", i ? "," : "", (unsigned long long)acc_hist[i]);
        std::fprintf(stderr, " rows/cycle=%.2f copied/cycle=%.2f planned tok/cycle=%.3f\n", double(rows) / c, double(copied) / c, expected / c);
    }
};

}  // namespace tqllm
