// The end of the compacted K/V prefix (src/kv/compacted_prefix.hpp) when an upload to the card fails, no GPU: the host's
// number and both numbers on the card must be equal whenever a forward reads them.
#include "../src/kv/compacted_prefix.hpp"

#include <cstdio>
#include <stdexcept>

namespace {
int failures = 0;
void expect(bool ok, const char * what) {
    if (!ok) { std::printf("FAIL %s\n", what); ++failures; }
}
struct Card {  // the two values the engine uploads one after the other
    int64_t segments = 0, offset = 0;
    int fail_at = 0;  // 1: the first upload throws, 2: the second, 3: the wait after them
    int uploads = 0;
    void operator()(int64_t end) {
        ++uploads;
        if (fail_at == 1) throw std::runtime_error("upload 1");
        segments = end;
        if (fail_at == 2) throw std::runtime_error("upload 2");
        offset = end;
        if (fail_at == 3) throw std::runtime_error("sync");
    }
    bool at(int64_t end) const { return segments == end && offset == end; }
};
template <class F> bool throws(F f) {
    try { f(); } catch (const std::runtime_error &) { return true; }
    return false;
}
}  // namespace

int main() {
    for (int fail = 1; fail <= 3; ++fail) {
        tqllm::CompactedPrefix p;
        Card c;
        p.move(8192, c);
        expect(p.end() == 8192 && c.at(8192), "a block that worked counts");
        c.fail_at = fail;
        expect(throws([&] { p.move(16384, c); }) && p.end() == 8192, "a block whose upload failed does not count");
        expect(throws([&] { p.sync(c); }) && p.end() == 8192, "the next forward fails too while the card does not answer");
        c.fail_at = 0;
        p.sync(c);
        expect(p.end() == 8192 && c.at(8192), "the next forward finds host and card equal");
        const int n = c.uploads;
        p.sync(c);
        expect(c.uploads == n, "nothing is sent when nothing failed");
        p.move(16384, c);
        expect(p.end() == 16384 && c.at(16384), "the block can be tried again");
        c.fail_at = fail;
        expect(throws([&] { p.move(0, c); }) && p.end() == 16384, "a failed reset leaves the number, so the reset comes again");
        c.fail_at = 0;
        p.move(0, c);
        expect(p.end() == 0 && c.at(0), "reset");
    }
    std::printf("compacted_prefix: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
