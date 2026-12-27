// The prompt windows shared by the MoE engines (src/core/prefill_windows.hpp).
#include "prefill_windows.hpp"

#include <cstdio>
#include <functional>
#include <stdexcept>

using namespace tqllm;
static int bad = 0;
static void check(bool ok, const char * what) { if (!ok) { ++bad; std::printf("FAIL %s\n", what); } }

int main() {
    // balanced: every token is covered, no pass is longer than allowed, and no plan needs more passes than plain windows
    for (int window : {64, 512, 4096})
        for (int stretch : {window, window + window / 8, 2 * window})
            for (int total = 1; total < 6 * window + 3; total += window > 100 ? 37 : 1) {
                const int w = balanced_prefill_window(total, window, stretch), n = (total + w - 1) / w;
                check(w > 0 && w <= std::max(window, stretch), "a window stays within its limit");
                check(n <= (total + window - 1) / window, "never more passes than plain windows");
                check(total - (n - 1) * w > 0, "no empty pass");
            }
    check(balanced_prefill_window(8318, 4096, 4608) == 4159, "a short rest is spread over two passes");
    check(balanced_prefill_window(8318, 4096, 4096) == 2773, "without room to stretch: three equal passes");
    check(balanced_prefill_window(0, 4096, 4096) == 0 && balanced_prefill_window(100, 4096, 4096) == 100, "short prompts");

    // the largest window that fits, in units
    const auto pick = [](int total, int unit, int room) {
        const auto w = largest_prefill_window(total, unit, [room](int n) { return n <= room ? std::optional<int>(n) : std::nullopt; });
        return w ? *w : 0;
    };
    check(pick(10000, 512, 20000) == 10000, "the whole prompt when it fits");
    check(pick(10000, 512, 9999) == 19 * 512, "else the next multiple");
    check(pick(16384, 512, 9000) == 17 * 512, "not half of it");
    check(pick(10000, 512, 1024) == 1024 && pick(10000, 512, 1023) == 0, "two units are the least");
    check(pick(700, 512, 700) == 700 && pick(700, 512, 699) == 0, "under two units: all or nothing");
    check(pick(512, 512, 9999) == 0 && pick(100, 0, 9999) == 0, "one unit is the plain path");
    for (int room = 0; room < 6000; room += 13) {
        const int w = pick(5000, 256, room);
        check(w <= room && (w == 0 || w == 5000 || w % 256 == 0) && (w >= 5000 || w == 0 || w + 256 > room || w + 256 > 5000), "nothing larger was left out");
    }

    check(agreed_prefill_window(std::vector<int32_t>{8192, 4096, 6144}, 512) == 4096, "ranks run the smallest vote");
    check(agreed_prefill_window(std::vector<int32_t>{8192, 512}, 512) == 0 && agreed_prefill_window(std::vector<int32_t>{}, 512) == 0, "no agreement: the plain path");

    // the cursor: stops are honoured, every token is read once, and the last pass is known before it runs
    PrefillCursor c(100, 1000); size_t read = 0; int lasts = 0; bool on_stop = false;
    while (!c.done()) {
        const int n = c.next(256, {0, 300, 5000, 100});
        check(n > 0 && n <= 256, "a pass within the limit");
        lasts += c.last(n); read += size_t(n); c.take(n); on_stop |= c.at == 300;
    }
    check(read == 900 && lasts == 1 && on_stop && c.passes == 4 && c.left() == 0, "the prompt is read once, with a stop");
    // Vector stops keep multi-turn resumed chunk widths identical to a cold full read from the same turn boundary.
    {
        const std::vector<size_t> turns = {280, 320, 365};
        std::vector<int> cold_tail, resumed;
        PrefillCursor cold(0, 367);
        while (!cold.done()) {
            const int n = cold.next(1024, turns);
            if (cold.at >= 320) cold_tail.push_back(n);
            cold.take(n);
        }
        PrefillCursor res(320, 367);
        while (!res.done()) {
            const int n = res.next(1024, turns);
            resumed.push_back(n);
            res.take(n);
        }
        check(cold_tail == resumed && resumed == std::vector<int>{45, 2}, "vector stops match cold and resumed chunk widths");
    }
    check(PrefillCursor(50, 20).done(), "an empty prompt");
    std::function<void(uint32_t, uint32_t, uint32_t)> none, thrower = [](uint32_t, uint32_t, uint32_t) { throw std::runtime_error("client gone"); };
    uint32_t seen = 0; const std::function<void(uint32_t, uint32_t, uint32_t)> ok = [&](uint32_t at, uint32_t end, uint32_t from) { seen = at + end + from; };
    report_prefill(none, c); report_prefill(thrower, c); report_prefill(ok, c);
    check(seen == 1000 + 1000 + 100, "progress in absolute positions");

    std::printf(bad ? "PREFILL_WINDOWS_FAILED\n" : "PREFILL_WINDOWS_OK\n");
    return bad ? 1 : 0;
}
