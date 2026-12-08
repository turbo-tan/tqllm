// CPU deterministic test for Inkling2Engine single-slot multi-turn state reuse (exact vs --turn-chunks fast).
#include "inkling2_turn_reuse.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

constexpr uint32_t kMockEos = 200006;
constexpr int kMockVocab = 32;

struct MockInklingModel {
    int chunk_sz = 64;
    int len = 0;
    uint64_t state = 0x9e3779b97f4a7c15ULL;
    std::vector<int> history;

    int keep_len = -1;
    uint64_t keep_state = 0;
    std::vector<int> keep_history;

    bool fail_snapshot = false;
    bool fail_restore = false;
    size_t prefill_tokens_run = 0;
    size_t snapshot_calls = 0;
    size_t reset_calls = 0;

    int chunk() const { return chunk_sz; }
    int length() const { return len; }
    int vocab() const { return kMockVocab; }

    void reset() {
        len = 0;
        state = 0x9e3779b97f4a7c15ULL;
        history.clear();
        ++reset_calls;
    }

    void snapshot() {
        ++snapshot_calls;
        if (fail_snapshot) throw std::runtime_error("mock snapshot OOM");
        keep_len = len;
        keep_state = state;
        keep_history = history;
    }

    bool restore() {
        if (fail_restore || keep_len < 0 || len < keep_len) return false;
        len = keep_len;
        state = keep_state;
        history = keep_history;
        return true;
    }

    // Chunk-size-sensitive state mixing (simulating GEMM vs GEMV floating-point order).
    void mix_chunk(const int * tokens, int n) {
        uint64_t acc = state ^ (uint64_t(n) * 0xbf58476d1ce4e5b9ULL);
        for (int i = 0; i < n; ++i) {
            acc ^= uint64_t(uint32_t(tokens[i])) + 0x9e3779b97f4a7c15ULL + (acc << 6) + (acc >> 2);
            acc *= 0x94d049bb133111ebULL;
            history.push_back(tokens[i]);
        }
        state = acc ^ (acc >> 31);
        len += n;
    }

    void fill_logits(std::vector<float> & lg) const {
        lg.resize(kMockVocab);
        for (int v = 0; v < kMockVocab; ++v) {
            const uint64_t z = state ^ (uint64_t(v + 1) * 0x517cc1b727220a95ULL);
            lg[size_t(v)] = float(int32_t((z ^ (z >> 29)) & 0xffff)) / 1024.0f;
        }
    }

    void forward(const int * tokens, int n, int want, std::vector<float> & lg) {
        (void) want;
        prefill_tokens_run += size_t(n);
        mix_chunk(tokens, n);
        fill_logits(lg);
    }

    int forward_greedy(int token) {
        mix_chunk(&token, 1);
        std::vector<float> lg;
        fill_logits(lg);
        return int(std::max_element(lg.begin(), lg.end()) - lg.begin());
    }
};

struct Harness {
    MockInklingModel m;
    tqllm::Inkling2TurnReuse reuse;
    uint32_t context = 1024;
    bool turn_fast = false;
    bool ignore_eos = false;
    std::vector<float> lg;
    std::vector<uint32_t> out;
    uint32_t tok = 0;
    size_t last_reused = 0;
    size_t last_prefilled = 0;

    void run_turn(const std::vector<uint32_t> & prompt, uint32_t gen_count, bool end_with_eos) {
        const size_t before_pf = m.prefill_tokens_run;
        const size_t done = reuse.begin_prefill(m, prompt);
        last_reused = done;
        std::vector<int> p(prompt.begin(), prompt.end());
        const size_t ch = size_t(m.chunk());
        for (size_t i = done; i < p.size(); i += ch) {
            const int n = int(std::min<size_t>(ch, p.size() - i));
            reuse.maybe_snapshot_before_chunk(m, prompt, i, done, ch, turn_fast);
            m.forward(p.data() + i, n, 1, lg);
        }
        last_prefilled = m.prefill_tokens_run - before_pf;
        reuse.ctx = prompt;
        tok = uint32_t(std::max_element(lg.begin(), lg.end()) - lg.begin());
        out.clear();
        if (gen_count > 0) {
            out.push_back(tok);
            for (uint32_t s = 1; s < gen_count; ++s) {
                const int t = int(tok);
                tok = uint32_t(m.forward_greedy(t));
                reuse.ctx.push_back(uint32_t(t));
                if (end_with_eos && s + 1 == gen_count) tok = kMockEos;
                out.push_back(tok);
            }
        }
        reuse.finish_turn(m, out, kMockEos, ignore_eos, context, turn_fast);
    }

    void abort_turn() {
        m.reset();
        reuse.clear();
        out.clear();
    }
};

std::vector<float> fresh_logits(int chunk_sz, const std::vector<uint32_t> & prompt) {
    MockInklingModel ref;
    ref.chunk_sz = chunk_sz;
    ref.reset();
    std::vector<int> p(prompt.begin(), prompt.end());
    std::vector<float> lg;
    for (size_t i = 0; i < p.size(); i += size_t(chunk_sz)) {
        const int n = int(std::min<size_t>(size_t(chunk_sz), p.size() - i));
        ref.forward(p.data() + i, n, 1, lg);
    }
    return lg;
}

std::vector<uint32_t> make_seq(size_t n, uint32_t seed) {
    std::vector<uint32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = uint32_t((seed + i * 7) % 29) + 1;
    return v;
}

}  // namespace

int main() {
    int fail = 0;
    auto check = [&](bool ok, const char * msg) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fail;
        }
    };

    // 1. Exact mode: Turn 1 (< chunk), Turn 2 (> chunk), Turn 3 (> 2*chunk), Turn 4 (same aligned boundary).
    {
        Harness h;
        h.turn_fast = false;
        h.m.chunk_sz = 64;

        // Turn 1: 24 tokens (< 64), generate 45 tokens.
        auto p1 = make_seq(24, 1);
        h.run_turn(p1, 45, false);
        check(h.last_reused == 0 && h.last_prefilled == 24, "exact turn 1: fresh prefill of 24");
        check(h.lg == fresh_logits(64, p1), "exact turn 1: bitwise logits match");
        check(h.reuse.keep.empty(), "exact turn 1: no aligned chunk boundary yet");

        // Turn 2: p1 + out1 + user2 (total 80 > 64).
        auto p2 = p1;
        p2.insert(p2.end(), h.out.begin(), h.out.end());
        auto u2 = make_seq(11, 100);
        p2.insert(p2.end(), u2.begin(), u2.end());
        check(p2.size() == 80, "exact turn 2 length 80");
        h.run_turn(p2, 55, false);
        check(h.last_reused == 0 && h.last_prefilled == 80, "exact turn 2: builds aligned 64 snapshot once > chunk");
        check(h.lg == fresh_logits(64, p2), "exact turn 2: bitwise logits match fresh from-0");
        check(h.reuse.keep.size() == 64, "exact turn 2: keep_ at 64");

        // Turn 3: p2 + out2 + tool + user3 (total 150 > 128 = 2*chunk).
        auto p3 = p2;
        p3.insert(p3.end(), h.out.begin(), h.out.end());
        auto u3 = make_seq(15, 200);
        p3.insert(p3.end(), u3.begin(), u3.end());
        check(p3.size() == 150, "exact turn 3 length 150");
        check(h.reuse.prefix_reuse(p3) == 64, "exact turn 3: prefix_reuse reports 64");
        h.run_turn(p3, 10, false);
        check(h.last_reused == 64 && h.last_prefilled == 86, "exact turn 3: restores 64 and forwards 86");
        check(h.lg == fresh_logits(64, p3), "exact turn 3: bitwise logits match fresh from-0");
        check(h.reuse.keep.size() == 128, "exact turn 3: keep_ advances to 128");

        // Turn 4: p3 + out3 + user4 (total 170 <= 192): restores 128 without redundant snapshot().
        auto p4 = p3;
        p4.insert(p4.end(), h.out.begin(), h.out.end());
        auto u4 = make_seq(10, 300);
        p4.insert(p4.end(), u4.begin(), u4.end());
        const size_t snaps_before = h.m.snapshot_calls;
        h.run_turn(p4, 5, false);
        check(h.last_reused == 128 && h.last_prefilled == 42, "exact turn 4: restores 128 and forwards 42");
        check(h.m.snapshot_calls == snaps_before, "exact turn 4: no redundant snapshot at same aligned boundary");
        check(h.lg == fresh_logits(64, p4), "exact turn 4: bitwise logits match fresh from-0");

        // Edit an earlier token inside keep_ -> invalidates keep_ cleanly and matches fresh from-0.
        auto p_edit = p4;
        p_edit[10] ^= 7;
        check(h.reuse.prefix_reuse(p_edit) == 0, "exact edit: prefix_reuse reports 0");
        h.run_turn(p_edit, 4, false);
        check(h.last_reused == 0 && h.last_prefilled == p_edit.size(), "exact edit: full re-prefill from 0");
        check(h.lg == fresh_logits(64, p_edit), "exact edit: bitwise logits match fresh from-0");
    }

    // 2. Fast mode (--turn-chunks fast): reuses entire prior turn (including final emitted token) with minimal delta prefill.
    {
        Harness h;
        h.turn_fast = true;
        h.m.chunk_sz = 64;

        // Turn 1: 24 (< chunk), generates 20 non-EOS tokens.
        auto p1 = make_seq(24, 11);
        h.run_turn(p1, 20, false);
        check(h.last_reused == 0 && h.last_prefilled == 24, "fast turn 1: fresh 24");
        check(h.reuse.keep.size() == 44, "fast turn 1: keep_ includes final non-EOS token (24+20)");

        // Turn 2: p1 + out1 + 12 user tokens = 56 (< chunk). Reuses all 44, prefills ONLY 12!
        auto p2 = p1;
        p2.insert(p2.end(), h.out.begin(), h.out.end());
        auto u2 = make_seq(12, 44);
        p2.insert(p2.end(), u2.begin(), u2.end());
        check(h.reuse.prefix_reuse(p2) == 44, "fast turn 2: prefix_reuse reports 44");
        h.run_turn(p2, 25, true);  // ends with kMockEos!
        check(h.last_reused == 44 && h.last_prefilled == 12, "fast turn 2: prefills only 12 delta tokens");
        // Since out2 ended with kMockEos, keep_ holds 56 + 24 = 80 (EOS excluded).
        check(h.reuse.keep.size() == 80, "fast turn 2: keep_ excludes trailing EOS");

        // Turn 3: p2 + out2[:-1] + tool+user delta (15 tokens) = 95 (> chunk). Reuses all 80, prefills ONLY 15!
        auto p3 = p2;
        p3.insert(p3.end(), h.out.begin(), h.out.end() - 1);
        auto u3 = make_seq(15, 77);
        p3.insert(p3.end(), u3.begin(), u3.end());
        h.run_turn(p3, 10, false);
        check(h.last_reused == 80 && h.last_prefilled == 15, "fast turn 3: prefills only 15 delta tokens");
        check(h.reuse.keep.size() == 105, "fast turn 3: keep_ at 105");

        // Turn 4: large tool response delta (> chunk, 80 delta tokens) -> reuses 105, prefills 80 in chunks.
        auto p4 = p3;
        p4.insert(p4.end(), h.out.begin(), h.out.end());
        auto u4 = make_seq(80, 99);
        p4.insert(p4.end(), u4.begin(), u4.end());
        h.run_turn(p4, 5, false);
        check(h.last_reused == 105 && h.last_prefilled == 80, "fast turn 4: reuses 105, prefills 80 delta tokens");

        // Edit earlier token -> invalidates keep_ and re-prefills from 0.
        auto p_edit = p4;
        p_edit[3] ^= 5;
        h.run_turn(p_edit, 3, false);
        check(h.last_reused == 0 && h.last_prefilled == p_edit.size(), "fast edit: invalidates keep_ and re-prefills");

        // Truncation (prompt <= keep_.size()) -> clean reset from 0.
        auto p_trunc = std::vector<uint32_t>(p_edit.begin(), p_edit.begin() + 20);
        h.run_turn(p_trunc, 3, false);
        check(h.last_reused == 0 && h.last_prefilled == 20, "fast truncation: clean reset from 0");
    }

    // 3. Snapshot failure, restore failure, and abort recovery.
    {
        Harness h;
        h.turn_fast = true;
        h.m.chunk_sz = 64;
        auto p1 = make_seq(20, 5);
        h.m.fail_snapshot = true;
        h.run_turn(p1, 5, false);  // must not throw or leave corrupt keep_
        check(h.out.size() == 5, "snapshot failure: turn still produces output");
        check(h.reuse.keep.empty(), "snapshot failure: keep_ cleared cleanly");

        h.m.fail_snapshot = false;
        h.run_turn(p1, 5, false);
        check(h.reuse.keep.size() == 25, "recovery after snapshot failure: keep_ populated");

        auto p2 = p1;
        p2.insert(p2.end(), h.out.begin(), h.out.end());
        p2.push_back(9);
        h.m.fail_restore = true;
        h.run_turn(p2, 2, false);
        check(h.last_reused == 0 && h.last_prefilled == p2.size(), "restore failure: falls back cleanly to prefill from 0");

        h.m.fail_restore = false;
        h.abort_turn();
        check(h.reuse.keep.empty() && h.reuse.ctx.empty(), "abort: clears reuse state");
    }

    std::printf(fail ? "inkling2-turn-reuse: FAIL (%d)\n" : "inkling2-turn-reuse: PASS\n", fail);
    return fail ? 1 : 0;
}
