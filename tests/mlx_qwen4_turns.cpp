// Turn reuse rules of the Qwen4 Metal engine (qwen4_turns.hpp): boundaries depend only on the prefix, so a resumed prefill
// runs the chunks of a cold one; short messages do not split it; the drafter's window is complete wherever it may draft.
#include "qwen4_turns.hpp"
#include <cstdio>
#include <vector>

using namespace tqllm::mlx_backend;
namespace {
int failures = 0;
void expect(bool ok, const char* what) {if (!ok) {std::fprintf(stderr, "FAIL %s\n", what); ++failures;}}
constexpr uint32_t IM = 7;
std::vector<uint32_t> chat(const std::vector<int>& bodies) {  // every message: IM, role, body tokens
    std::vector<uint32_t> p;
    for (size_t m = 0; m < bodies.size(); ++m) {
        p.push_back(IM); p.push_back(8 + uint32_t(m % 2));
        for (int i = 0; i < bodies[m]; ++i) p.push_back(100 + uint32_t(p.size() % 50));
    }
    return p;
}
std::vector<uint32_t> chunks(const std::vector<uint32_t>& prompt, uint32_t from, uint32_t chunk) {
    const auto starts = qwen4_turn_starts(prompt, IM);
    std::vector<uint32_t> ends;
    for (uint32_t t = from; t < prompt.size();) {t = turn_chunk_end(starts, t, uint32_t(prompt.size()), chunk); ends.push_back(t);}
    return ends;
}
}  // namespace

int main() {
    // an agent's history of 200 short messages: chunks of at least a segment, not one per message
    {
        const auto p = chat(std::vector<int>(200, 58));
        const auto starts = qwen4_turn_starts(p, IM);
        expect(message_starts(p, IM).size() > 180 && starts.size() < p.size() / kQwen4Segment + 1, "short messages share a chunk");
        uint32_t last = 0;
        for (uint32_t s : starts) {expect(p[s] == IM && s - last >= kQwen4Segment, "a boundary is a message start, a segment apart"); last = s;}
        expect(p.size() - last < kQwen4Segment + 60, "the last boundary is less than a segment and a message from the end");
    }
    // a conversation growing by short and long messages: each turn resumes at the state the one before kept
    for (uint32_t chunk : {4096u, 2048u}) {
        std::vector<int> bodies{3000, 9000, 3};
        std::vector<uint32_t> held, at;
        for (int turn = 0; turn < 12; ++turn) {
            const auto p = chat(bodies);
            const size_t common = size_t(std::mismatch(held.begin(), held.end(), p.begin()).first - held.begin());
            const int i = qwen4_resume_point(at, held.size(), common);
            expect(turn == 0 ? i < 0 : i >= 0 && size_t(i) + 1 == at.size(), "a next turn resumes at the newest kept position");
            const uint32_t from = i < 0 ? 0 : at[size_t(i)];
            const auto cold = chunks(p, 0, chunk), resumed = chunks(p, from, chunk);
            expect(cold.size() >= resumed.size() && std::equal(resumed.rbegin(), resumed.rend(), cold.rbegin()), "resumed chunks == cold chunks");
            expect(from == 0 || std::find(cold.begin(), cold.end(), from) != cold.end(), "a cold read has a chunk end at the kept position");
            for (uint32_t s : qwen4_turn_starts(p, IM)) if (s > from) at.push_back(s);
            at = qwen4_kept_positions(at);
            expect(at.size() <= kQwen4Points && at.front() == 3002, "the system message's end stays, with the newest positions");
            held.assign(p.begin(), p.begin() + at.back() + 2);
            // the drafter: at every kept position and at the prompt's end its window is whole
            for (uint32_t window : {2048u, 512u}) {
                auto targets = qwen4_kept_positions(qwen4_turn_starts(p, IM));
                targets.push_back(uint32_t(p.size()));
                uint32_t b = 0, have = 0;  // rows held without a gap before the current end
                for (uint32_t e : cold) {
                    have = qwen4_draft_features(b, e, window, targets) ? std::min(window, have + e - b) : 0;
                    if (std::find(targets.begin(), targets.end(), e) != targets.end())
                        expect(have == std::min(window, e), "the drafter's window is whole");
                    b = e;
                }
            }
            // the answer comes back rendered differently after the generation prompt; then a user message and the next prompt
            bodies.back() = 40 + turn * 90;
            bodies.push_back(turn % 3 ? 30 : 700);
            bodies.push_back(3);
        }
    }
    // what a changed prompt shares
    {
        const std::vector<uint32_t> at{3000, 9000, 20000};
        expect(qwen4_resume_point(at, 20002, 20002) == 2, "the whole kept text: the newest position");
        expect(qwen4_resume_point(at, 20002, 20001) == 1, "another role at the newest position: the one before");
        expect(qwen4_resume_point(at, 20002, 9500) == 1 && qwen4_resume_point(at, 20002, 8000) == 0, "an edit falls back to the position before it");
        expect(qwen4_resume_point(at, 20002, 2999) == -1 && qwen4_resume_point({}, 0, 0) == -1, "nothing shared");
        expect(qwen4_resume_point(at, 20001, 20001) == 2, "a position whose next role is not known yet");
        expect(qwen4_resume_point(at, 20000, 20000) == 1, "never at the end of the prompt itself");
    }
    // short prompts and models without the template's token: one pass, nothing kept
    expect(qwen4_turn_starts(chat({700, 200}), IM).empty() && qwen4_turn_starts(chat({9000, 3}), ~0u).empty(), "no boundary");
    if (failures) return 1;
    std::printf("PASS Qwen4 turn reuse rules\n");
    return 0;
}
