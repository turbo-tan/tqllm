// Expert waves through the two halves of the transient scratch (src/experts/staged_waves.hpp), on a mock card.
#include "staged_waves.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

using namespace tqllm;
static int bad = 0;
static void check(bool ok, const char * what) { if (!ok) { ++bad; std::printf("FAIL %s\n", what); } }

// logs every call: "u" upload, "w" wait, "c" compute, "r" release, "b" between, each with the half's number
struct MockBank {
    struct TransientScratchBatch { int slot_base = 0, count = 0, group = 0; };
    static constexpr int kHalf = 4;
    std::string log;
    bool held[2] = {false, false};
    TransientScratchBatch stage_transient_scratch(int, const std::vector<int> & ids, const std::vector<const char *> & blocks, int group) {
        if (held[group]) throw std::logic_error("this half is still in use");
        if (ids.size() != blocks.size() || ids.size() > size_t(kHalf)) throw std::logic_error("a wave does not fit");
        held[group] = true;
        note('u', group);
        return {group * kHalf, int(ids.size()), group};
    }
    void wait_transient_scratch(int g) { note('w', g); }
    void release_transient_scratch(int g) { held[g] = false; note('r', g); }
    void note(char what, int g) { log += what; log += char('0' + g); log += ' '; }
};
using Wave = ExpertWave<MockBank>;

static std::vector<int> run_all(MockBank & bank, int experts, int limit, int & group, int throw_at = -1) {
    std::vector<int> ids, seen;
    for (int i = 0; i < experts; ++i) ids.push_back(100 + i);
    const std::vector<const char *> blocks(ids.size(), "block");
    size_t at = 0; int computed = 0;
    StagedWaves<MockBank, Wave> waves(bank, [&](int g) -> std::optional<Wave> {
        Wave w;
        if (!stage_expert_wave(bank, 0, ids, blocks, limit, g, at, w)) return std::nullopt;
        return w;
    }, group);
    waves.run([&](const Wave & w, int g) {
        bank.wait_transient_scratch(g);
        if (computed++ == throw_at) throw std::runtime_error("kernel");
        check(w.batch.group == g && w.batch.count == int(w.ids.size()), "a wave knows its half");
        for (size_t i = 0; i < w.ids.size(); ++i) { check(w.slots[i] == g * MockBank::kHalf + int(i), "slots follow the half"); seen.push_back(w.ids[i]); }
        bank.note('c', g);
    }, [&] { bank.log += "b "; });
    group = waves.next_group();
    return seen;
}

int main() {
    {
        MockBank bank; int group = 0;
        const auto seen = run_all(bank, 10, 4, group);
        check(bank.log == "u0 u1 w0 c0 r0 b u0 w1 c1 r1 b w0 c0 r0 b ", "the next wave uploads before the current one computes");
        check(seen.size() == 10 && seen.front() == 100 && seen.back() == 109, "every expert once, in order");
        check(group == 1, "the next set starts in the other half");
        bank.log.clear(); run_all(bank, 3, 4, group);
        check(bank.log == "u1 w1 c1 r1 b " && group == 0, "one wave in the half asked for");
        bank.log.clear(); run_all(bank, 0, 4, group);
        check(bank.log.empty() && group == 0, "no experts: nothing happens");
        run_all(bank, 5, 0, group);
        check(bank.log.empty(), "no scratch: nothing happens");
    }
    {
        // the first wave travels while the resident experts compute
        MockBank bank; size_t at = 0; const std::vector<int> ids{1, 2}; const std::vector<const char *> blocks(2, "b");
        StagedWaves<MockBank, Wave> waves(bank, [&](int g) -> std::optional<Wave> { Wave w; if (!stage_expert_wave(bank, 0, ids, blocks, 4, g, at, w)) return std::nullopt; return w; });
        waves.begin(); bank.log += "residents "; waves.begin();
        waves.run([&](const Wave &, int g) { bank.wait_transient_scratch(g); });
        check(bank.log == "u0 residents w0 r0 ", "begin() uploads once");
    }
    {
        // a wave that was uploaded and never computed gives its half back
        MockBank bank; size_t at = 0; const std::vector<int> ids{1}; const std::vector<const char *> blocks(1, "b");
        { StagedWaves<MockBank, Wave> waves(bank, [&](int g) -> std::optional<Wave> { Wave w; if (!stage_expert_wave(bank, 0, ids, blocks, 4, g, at, w)) return std::nullopt; return w; }); waves.begin(); }
        check(bank.log == "u0 w0 r0 " && !bank.held[0], "given up before it ran");
        bank.log.clear(); at = 0;
        StagedWaves<MockBank, Wave> waves(bank, [&](int g) -> std::optional<Wave> { Wave w; if (!stage_expert_wave(bank, 0, ids, blocks, 4, g, at, w)) return std::nullopt; return w; });
        waves.begin(); waves.drop(); at = 0;
        waves.run([&](const Wave &, int) { check(false, "nothing runs after drop()"); });
        check(bank.log == "u0 w0 r0 " && !bank.held[0], "drop() frees the half at once, and only once");
        for (int at_wave = 0; at_wave < 3; ++at_wave) {
            int group = 0; bool threw = false; bank.log.clear();
            try { run_all(bank, 12, 4, group, at_wave); } catch (const std::runtime_error &) { threw = true; }
            check(threw && !bank.held[0] && !bank.held[1], "a failed wave leaves both halves free");
        }
        int group = 0; check(run_all(bank, 9, 4, group).size() == 9, "and the scratch works afterwards");
    }
    std::printf(bad ? "STAGED_WAVES_FAILED\n" : "STAGED_WAVES_OK\n");
    return bad ? 1 : 0;
}
