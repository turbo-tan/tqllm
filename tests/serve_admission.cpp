// tools/serve/admission.hpp: out of memory at a request's prefill queues it while others run (owner 11-06), fails alone.
#include "../tools/serve/admission.hpp"
#include <cstdio>
int main() {
    using namespace tqserve;
    int fails = 0;
    auto expect = [&](bool ok, const char * what) { if (!ok) { std::printf("FAIL %s\n", what); ++fails; } };
    expect(on_prefill_error("out of memory (fn_engine_prefill.cpp:120)", 3) == OnOom::Requeue, "OOM beside running requests: queued");
    expect(on_prefill_error("out of memory (fn_engine_prefill.cpp:120)", 0) == OnOom::Fail, "OOM with nothing else running: an error");
    expect(on_prefill_error("glm5next: prefill beyond the context", 3) == OnOom::Fail, "other errors still fail");
    expect(on_prefill_error(nullptr, 3) == OnOom::Fail, "no message: fail");
    expect(on_prefill_error("generation failed: prefill plan: 4459 MB needed, 4320 MB free after releasing 0 banks", 1) == OnOom::Requeue,
           "a prefill plan short of memory beside a running request: queued");
    expect(on_prefill_error("prefill plan: 4459 MB needed, 4320 MB free after releasing 0 banks", 0) == OnOom::Fail,
           "a prefill plan short of memory with nothing else running: an error");
    expect(on_prefill_error("prefill plan room: 12544 MB fixed", 1) == OnOom::Fail, "other prefill plan messages still fail");
    expect(!admission_open(4, 5) && admission_open(5, 5) && admission_open(9, 0), "admission waits for one finish after a requeue");
    // shared prefixes: the slot holding 32K of this prompt lends it; a few hundred tokens more is not worth a copy
    {
        const unsigned held[4] = {0, 32000, 31000, 0};
        expect(share_source(4, 3, 0, [&](int o) { return held[o]; }) == 1, "the slot covering most of the prompt lends its state");
        expect(share_source(4, 1, 32000, [&](int o) { return held[o]; }) == -1, "the slot that holds it shares nothing with itself");
        expect(share_source(4, 3, 30000, [&](int o) { return held[o]; }) == -1, "under 4096 tokens more than own: no copy");
        expect(share_source(1, 0, 0, [&](int) { return 99999u; }) == -1, "one slot: nothing to share");
        // what the request reuses in the end; own_asks: whole-prompt comparisons for its own slot
        unsigned own_now = 0; int own_asks = 0, lends = 0, other_asks = 0;
        const auto ask = [&](int slot, size_t tokens, unsigned own, bool lent) {
            own_now = own; own_asks = lends = other_asks = 0;
            return reuse_after_share(4, slot, tokens, [&](int o) { if (o != slot) { ++other_asks; return held[o]; } ++own_asks; return own_now; },
                                     [&](int from) { ++lends; if (lent) own_now = held[from]; return lent; });
        };
        expect(ask(1, 131000, 130000, true) == 130000 && own_asks == 1 && lends == 0, "a next turn in its own slot: its prefix is compared once");
        expect(ask(1, 131000, 130950, true) == 130950 && other_asks == 0 && lends == 0, "a normal next turn: no other slot is asked");
        expect(ask(3, 32000, 27905, true) == 27905 && other_asks == 0, "4095 tokens left to read: no slot can hold 4096 more");
        expect(ask(3, 32000, 27904, true) == 32000 && other_asks == 3 && lends == 1, "4096 left: the slot that holds all of it lends");
        expect(ask(3, 100, 100, true) == 100 && other_asks == 0, "a prompt shorter than the gain: nothing asked");
        expect(ask(3, 40000, 0, true) == 32000 && own_asks == 2 && lends == 1, "a lent prefix: asked again, all of it counts");
        expect(ask(3, 40000, 0, false) == 0 && own_asks == 1 && lends == 1, "not lent (the park has no room): its own");
        expect(ask(3, 4096, 0, true) == 0 && lends == 0, "a short prompt never borrows");
    }
    std::printf("serve admission: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
