// Expert waves through the two halves of the transient scratch (src/experts/staged_waves.hpp), on a mock card.
#include "staged_waves.hpp"

#include <cstdint>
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
    {
        // When stage_ready() returns false, compute + release + between run BEFORE the blocking stage_into(next).
        MockBank bank;
        size_t at = 0;
        const std::vector<int> ids{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        const std::vector<const char *> blocks(ids.size(), "b");
        std::vector<int> seen;
        int iter = 0;
        StagedWaves<MockBank, Wave> waves(bank, [&](int g) -> std::optional<Wave> {
            Wave w;
            if (!stage_expert_wave(bank, 0, ids, blocks, 4, g, at, w)) return std::nullopt;
            return w;
        });
        waves.run(
            [&](const Wave & w, int g) {
                bank.wait_transient_scratch(g);
                bank.note('c', g);
                seen.insert(seen.end(), w.ids.begin(), w.ids.end());
            },
            [&] { bank.log += "b "; },
            [&] { return (iter++ != 0); });  // wave 0->1 blocks; wave 1->2 prefetches normally
        check(bank.log == "u0 w0 c0 r0 b u1 u0 w1 c1 r1 b w0 c0 r0 b " &&
                  seen == ids && waves.next_group() == 1 && !bank.held[0] && !bank.held[1],
              "stage_ready()==false runs compute+release+between before blocking stage_into");

        // stage_ready()==false on every wave (including final wave returning nullopt), first_group=1, explicit begin().
        bank.log.clear(); at = 0; seen.clear();
        StagedWaves<MockBank, Wave> waves_all_false(
            bank,
            [&](int g) -> std::optional<Wave> {
                Wave w;
                if (!stage_expert_wave(bank, 0, ids, blocks, 4, g, at, w)) return std::nullopt;
                return w;
            },
            /*first_group=*/1);
        waves_all_false.begin();
        waves_all_false.run(
            [&](const Wave & w, int g) {
                bank.wait_transient_scratch(g);
                bank.note('c', g);
                seen.insert(seen.end(), w.ids.begin(), w.ids.end());
            },
            [&] { bank.log += "b "; },
            [] { return false; });
        check(bank.log == "u1 w1 c1 r1 b u0 w0 c0 r0 b u1 w1 c1 r1 b " &&
                  seen == ids && waves_all_false.next_group() == 0 && !bank.held[0] && !bank.held[1],
              "stage_ready()==false on all waves preserves order, next_group, and drops cleanly");

        // 0 waves and 1 wave with stage_ready()==false.
        bank.log.clear();
        int ready_calls = 0;
        StagedWaves<MockBank, Wave> empty_w(bank, [](int) -> std::optional<Wave> { return std::nullopt; });
        empty_w.run([](const Wave &, int) { check(false, "0 waves must not compute"); }, [] {},
                    [&] { ++ready_calls; return false; });
        check(ready_calls == 0 && bank.log.empty() && empty_w.next_group() == 0 && !bank.held[0] && !bank.held[1],
              "0 waves never invokes stage_ready");

        bank.log.clear(); at = 0; ready_calls = 0;
        const std::vector<int> one_id{42};
        const std::vector<const char *> one_blk(1, "b");
        StagedWaves<MockBank, Wave> one_w(bank, [&](int g) -> std::optional<Wave> {
            Wave w;
            if (!stage_expert_wave(bank, 0, one_id, one_blk, 4, g, at, w)) return std::nullopt;
            return w;
        });
        one_w.run([&](const Wave &, int g) { bank.wait_transient_scratch(g); bank.note('c', g); },
                  [&] { bank.log += "b "; },
                  [&] { ++ready_calls; return false; });
        check(ready_calls == 1 && bank.log == "u0 w0 c0 r0 b " && one_w.next_group() == 1 && !bank.held[0] && !bank.held[1],
              "1 wave with stage_ready()==false frees both halves and advances next_group");

        // Exception unwinding across all 4 throw sites when stage_ready()==false leaves both halves free.
        for (int site = 0; site < 4; ++site) {
            bank.log.clear(); at = 0;
            int stage_calls = 0;
            bool threw = false;
            try {
                StagedWaves<MockBank, Wave> tw(bank, [&](int g) -> std::optional<Wave> {
                    if (site == 3 && ++stage_calls == 2) throw std::runtime_error("deferred stage");
                    Wave w;
                    if (!stage_expert_wave(bank, 0, ids, blocks, 4, g, at, w)) return std::nullopt;
                    return w;
                });
                tw.run(
                    [&](const Wave &, int g) {
                        bank.wait_transient_scratch(g);
                        if (site == 1) throw std::runtime_error("compute");
                    },
                    [&] {
                        if (site == 2) throw std::runtime_error("between");
                    },
                    [&] {
                        if (site == 0) throw std::runtime_error("stage_ready");
                        return false;
                    });
            } catch (const std::runtime_error &) {
                threw = true;
            }
            check(threw && !bank.held[0] && !bank.held[1],
                  "exception under stage_ready()==false releases both scratch halves");
        }
    }
    {
        // nvme_stage_ring_min_avail_ram(buf_bytes, reserve_bytes):
        // reserve + 2*buf_bytes + min(buf_bytes, reserve/16) (or buf_bytes/2 when reserve == 0), overflow-safe.
        constexpr size_t MiB = size_t(1) << 20;
        constexpr size_t GiB = size_t(1) << 30;
        check(nvme_stage_ring_min_avail_ram(0, 0) == 0, "ring RAM floor with zero buf and reserve is zero");
        check(nvme_stage_ring_min_avail_ram(64u * MiB, 0) == 160u * MiB,
              "ring RAM floor with zero reserve adds 2*buf + buf/2 slack");
        check(nvme_stage_ring_min_avail_ram(256u * MiB, 4u * GiB) == 4u * GiB + 768u * MiB,
              "ring RAM floor adds reserve + 2*buf + reserve/16 cushion when buf >= reserve/16");
        check(nvme_stage_ring_min_avail_ram(64u * MiB, 4u * GiB) == 4u * GiB + 192u * MiB,
              "ring RAM floor scales cushion down to buf when buf < reserve/16");
        check(nvme_stage_ring_min_avail_ram(SIZE_MAX, 1024u) == SIZE_MAX,
              "ring RAM floor saturates on SIZE_MAX buf without overflow");
        check(nvme_stage_ring_min_avail_ram(64u * MiB, SIZE_MAX) == SIZE_MAX,
              "ring RAM floor saturates on SIZE_MAX reserve without overflow");
        check(nvme_stage_ring_min_avail_ram(64u * MiB, SIZE_MAX - 140u * MiB) == SIZE_MAX,
              "ring RAM floor saturates on slack addition without overflow");
    }
    {
        // plan_balanced_nvme_waves: empty/zero, single wave, balanced multi-wave, primed wave 0
        check(plan_balanced_nvme_waves(0, 20, 4).empty(), "balanced waves: zero items produces empty plan");
        check(plan_balanced_nvme_waves(10, 0, 4).empty(), "balanced waves: zero max_wave produces empty plan");

        auto check_cover = [](const std::vector<BalancedWave> & ws, size_t total, size_t max_wave, const char * tag) {
            size_t pos = 0;
            for (size_t i = 0; i < ws.size(); ++i) {
                check(ws[i].begin == pos, tag);
                check(ws[i].count > 0 && ws[i].count <= max_wave, tag);
                check(ws[i].slot == int(i & 1u), tag);
                pos += ws[i].count;
            }
            check(pos == total, tag);
        };

        // Without priming (e.g. RAM hits already occupy GPU during wave 0): 41 items, cap 20 -> 3 waves: 14, 14, 13.
        const auto w_unprimed = plan_balanced_nvme_waves(41, 20, 0);
        check_cover(w_unprimed, 41, 20, "balanced unprimed 41/20 coverage and alternating slots");
        check(w_unprimed.size() == 3 && w_unprimed[0].count == 14 && w_unprimed[1].count == 14 && w_unprimed[2].count == 13,
              "balanced unprimed 41/20 splits evenly as 14+14+13 instead of 20+20+1");

        // With priming (scr_cold empty): 45 items, cap 20, prime 4 -> wave 0 = 4, rem 41 -> 14, 14, 13 (4 waves).
        const auto w_primed = plan_balanced_nvme_waves(45, 20, 4);
        check_cover(w_primed, 45, 20, "balanced primed 45/20/4 coverage and alternating slots");
        check(w_primed.size() == 4 && w_primed[0].count == 4 && w_primed[1].count == 14 &&
                  w_primed[2].count == 14 && w_primed[3].count == 13,
              "balanced primed 45/20/4 primes wave 0 with 4 and balances remainder 14+14+13");

        // Prime >= total collapses cleanly to a single wave.
        const auto w_small = plan_balanced_nvme_waves(3, 20, 4);
        check_cover(w_small, 3, 20, "balanced primed 3/20/4 single wave");
        check(w_small.size() == 1 && w_small[0].count == 3 && w_small[0].slot == 0,
              "balanced primed 3/20/4 emits one wave of 3 in slot 0");

        // Prime > max_wave clamps wave 0 to max_wave.
        const auto w_clamp = plan_balanced_nvme_waves(10, 4, 8);
        check_cover(w_clamp, 10, 4, "balanced prime > max_wave clamped to max_wave");
        check(w_clamp.size() == 3 && w_clamp[0].count == 4 && w_clamp[1].count == 3 && w_clamp[2].count == 3,
              "balanced prime > max_wave emits 4+3+3");

        // Shrinking tail wave reduces exposed post-NVMe GPU work when rem > max_wave, and stays no-op for single wave.
        const auto w_tail = plan_balanced_nvme_waves(172, 20, 0, 8);
        check_cover(w_tail, 172, 20, "balanced tail 172/20/0/8 coverage and alternating slots");
        check(w_tail.size() == 10 && w_tail.front().count == 19 && w_tail.back().count == 8,
              "balanced tail 172/20/0/8 reserves an 8-expert tail wave after balanced 18-19 body waves");
        const auto w_tail_single = plan_balanced_nvme_waves(20, 20, 0, 8);
        check_cover(w_tail_single, 20, 20, "balanced tail single-wave 20/20/0/8 coverage");
        check(w_tail_single.size() == 1 && w_tail_single[0].count == 20,
              "balanced tail 20/20/0/8 does not split a single wave");
        const auto w_prime_tail = plan_balanced_nvme_waves(45, 20, 4, 8);
        check_cover(w_prime_tail, 45, 20, "balanced prime+tail 45/20/4/8 coverage and alternating slots");
        check(w_prime_tail.size() == 4 && w_prime_tail[0].count == 4 && w_prime_tail[1].count == 17 &&
                  w_prime_tail[2].count == 16 && w_prime_tail[3].count == 8,
              "balanced prime+tail 45/20/4/8 emits 4 + 17 + 16 + 8");

        // Boundary cases: count=1, max_wave=1, prime==max_wave, tail>=max_wave, rem==max_wave+1 with tail==max_wave-1.
        const auto w_one = plan_balanced_nvme_waves(1, 20, 4, 8);
        check_cover(w_one, 1, 20, "balanced count=1 boundary");
        check(w_one.size() == 1 && w_one[0].count == 1, "balanced count=1 emits 1 wave");
        const auto w_mw1 = plan_balanced_nvme_waves(4, 1, 1, 1);
        check_cover(w_mw1, 4, 1, "balanced max_wave=1 boundary");
        check(w_mw1.size() == 4, "balanced max_wave=1 emits 4 single-item waves");
        const auto w_peq = plan_balanced_nvme_waves(10, 4, 4, 2);
        check_cover(w_peq, 10, 4, "balanced prime==max_wave boundary");
        check(w_peq.size() == 3 && w_peq[0].count == 4 && w_peq[1].count == 4 && w_peq[2].count == 2,
              "balanced prime==max_wave with tail emits 4+4+2");
        const auto w_tge = plan_balanced_nvme_waves(21, 20, 0, 20);
        check_cover(w_tge, 21, 20, "balanced tail>=max_wave boundary");
        check(w_tge.size() == 2 && w_tge[0].count == 11 && w_tge[1].count == 10,
              "balanced tail>=max_wave disables tail reservation and splits evenly 11+10");
        const auto w_t19 = plan_balanced_nvme_waves(21, 20, 0, 19);
        check_cover(w_t19, 21, 20, "balanced rem==max_wave+1 tail==max_wave-1 boundary");
        check(w_t19.size() == 2 && w_t19[0].count == 2 && w_t19[1].count == 19,
              "balanced rem==21 max_wave==20 tail==19 emits 2+19");
    }
    std::printf(bad ? "STAGED_WAVES_FAILED\n" : "STAGED_WAVES_OK\n");
    return bad ? 1 : 0;
}
