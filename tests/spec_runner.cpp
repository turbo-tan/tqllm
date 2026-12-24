// Unit tests for the shared speculative step (src/spec/spec_runner.hpp), no GPU: a scripted model and drafter run whole
// answers through the runner and through the loops the engines had before it, written out here again. Both must give the
// same tokens, model state, position and statistics. Then the edges one by one.
#include "spec_runner.hpp"

#include <cstdio>
#include <functional>
#include <random>
#include <string>

using namespace tqllm::spec;
using Ids = std::vector<uint32_t>;

namespace {
int failures = 0;
void expect(bool ok, const std::string & what) {
    if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++failures; }
}

constexpr uint32_t kEos = 0, kVocab = 12;
uint64_t mix(uint64_t h) { h ^= h >> 31; h *= 0x9E3779B97F4A7C15ull; return h ^ (h >> 29); }

struct Script {
    uint64_t seed = 1;
    bool sampled = false;     // the draw also depends on the output index, and on a penalty over the whole history
    int eos_every = 40;       // one in n tokens ends the answer (0: never)
    int quality = 80;         // per cent of drafts that hold the model's token
    bool tree = false;
    int width = 6;            // drafts wanted per step
};

// The model: its state is the list of tokens it has read.
struct Model {
    Script c;
    Ids held;
    std::vector<uint32_t> forwards;  // rows of every forward, in order

    uint32_t next(const Ids & read) const {
        uint64_t h = mix(c.seed);
        for (size_t i = read.size() > 3 ? read.size() - 3 : 0; i < read.size(); ++i) h = mix(h + read[i] + 1);
        if (c.sampled) {
            h = mix(h + 1000003 * read.size());
            for (const uint32_t t : read) h += t;  // a penalty reads every accepted token
            h = mix(h);
        }
        if (c.eos_every && h % uint64_t(c.eos_every) == 0) return kEos;
        return 1 + uint32_t((h >> 8) % (kVocab - 1));
    }
    // drafts from the script alone, so two runs in the same state draft the same
    void draft(const Ids & read, int budget, SpecBlock<> & b) const {
        std::mt19937_64 rng(mix(c.seed * 31 + read.size()));
        const int n = std::min(budget, c.width);
        std::vector<Ids> path{read};
        if (c.tree) b.parent.assign(1, -1);
        for (int tries = 0; b.drafts() < n && tries < 200; ++tries) {
            const int p = c.tree ? int(rng() % uint64_t(b.rows())) : b.rows() - 1;
            const uint32_t t = int(rng() % 100) < c.quality ? next(path[size_t(p)]) : uint32_t(rng() % kVocab);
            if (c.tree && b.child(p, t) >= 0) continue;  // siblings differ
            b.tok.push_back(t);
            if (c.tree) b.parent.push_back(p);
            path.push_back(path[size_t(p)]);
            path.back().push_back(t);
        }
    }
    Ids read_to(const SpecBlock<> & b, int row) const {
        Ids up;
        for (int r = row; r >= 0; r = b.chain() ? r - 1 : b.parent[size_t(r)]) up.push_back(b.tok[size_t(r)]);
        Ids read = held;
        read.insert(read.end(), up.rbegin(), up.rend());
        return read;
    }
    void keep(const SpecBlock<> & b, const std::vector<int> & path) { for (const int r : path) held.push_back(b.tok[size_t(r)]); }
};

struct Run {
    Model m;
    Ids out;
    uint32_t pending = 0, pos = 0;
    size_t limit = 0, capacity = 0;
    bool ignore_eos = false;
    SpecCounters n;
    uint64_t committed = 0;  // accepted drafts, as commit() was told
    size_t emitted = 0;
    int calls = 0;
    bool done = false;
    bool ends(uint32_t t) const { return t == kEos && !ignore_eos; }
};

Run begin(const Script & c, size_t limit, size_t capacity, bool ignore_eos, bool anchor_in_output, bool eos_in_output) {
    Run r;
    r.m.c = c;
    r.m.held = {3, 1, 4, 1, 5};
    r.pending = r.m.next(r.m.held);
    r.pos = uint32_t(r.m.held.size());
    r.limit = limit; r.capacity = capacity; r.ignore_eos = ignore_eos;
    if (anchor_in_output && (!r.ends(r.pending) || eos_in_output)) r.out.push_back(r.pending);
    return r;
}

struct Ops {
    Run & r;
    bool full_block = false;  // drafts past the answer's end: the walk cuts them
    bool ends(uint32_t t) const { return r.ends(t); }
    void begin() {}
    int depth() const { return r.m.c.width; }
    bool draft(int budget, SpecBlock<> & b) {
        r.m.draft(r.m.read_to(b, 0), full_block ? r.m.c.width : budget, b);
        return b.drafts() > 0;
    }
    uint32_t plain(uint32_t anchor) {
        r.m.held.push_back(anchor);
        r.m.forwards.push_back(1);
        return r.m.next(r.m.held);
    }
    void verify(SpecBlock<> & b) { r.m.forwards.push_back(uint32_t(b.rows())); }
    uint32_t target(const SpecBlock<> & b, int row, int) const { return r.m.next(r.m.read_to(b, row)); }
    void commit(const SpecBlock<> & b, const SpecWalk<> & w) { r.m.keep(b, w.path); r.committed += uint64_t(w.accepted()); }
    void emitted(const uint32_t *, size_t n) { r.emitted += n; }
};

template <class Rule> void run_new(Run & r, bool full_block = false) {
    SpecRunner<Rule> runner;
    while (runner.advance({r.out, r.pending, r.pos, r.limit, r.capacity}, r.n, Ops{r, full_block})) ++r.calls;
}

// One batched step over several slots from the runner's parts, as Muse's spec_step() does it. False when no slot is live.
template <class Rule> bool batched_step(std::vector<Run> & slots) {
    using Runner = SpecRunner<Rule>;
    struct Live { Run * r; SpecBlock<> block; };
    std::vector<Live> live;
    for (auto & r : slots) {
        typename Runner::Seq s{r.out, r.pending, r.pos, r.limit, r.capacity};
        if (r.done || (r.done = !Runner::open(s, Ops{r}))) continue;
        live.push_back({&r, {}});
        live.back().block.start(r.pending);
        const int want = Runner::budget(s, r.m.c.width);
        if (want > 0) Ops{r}.draft(want, live.back().block);
    }
    for (auto & l : live) l.r->m.forwards.push_back(uint32_t(l.block.rows()));  // the one forward
    SpecWalk<> w;  // shared by the slots, as in the engine
    for (auto & l : live) {
        Run & r = *l.r;
        Ops ops{r};
        typename Runner::Seq s{r.out, r.pending, r.pos, r.limit, r.capacity};
        Runner::walk(s, l.block, ops, w);
        ops.commit(l.block, w);
        r.done = !Runner::settle(s, l.block, w, ops, r.n);
    }
    return !live.empty();
}

std::vector<int> old_walk(const Run & r, const SpecBlock<> & b, bool stop_at_eos) {
    std::vector<int> path{0};
    for (;;) {
        const uint32_t t = r.m.next(r.m.read_to(b, path.back()));
        if (stop_at_eos && r.ends(t)) return path;
        int next = -1;
        for (int c = path.back() + 1; c < b.rows() && next < 0; ++c)
            if ((b.chain() ? c - 1 : b.parent[size_t(c)]) == path.back() && b.tok[size_t(c)] == t) next = c;
        if (next < 0) return path;
        path.push_back(next);
    }
}

// Muse: the step adds the anchor, an end-of-sequence token is not output. The old state ran on past an accepted one.
struct MuseRule : SpecRule { static constexpr bool anchor_in_output = false; static constexpr size_t spare_context = 1; };
bool old_muse(Run & r) {
    if (r.ends(r.pending)) return false;
    r.out.push_back(r.pending);
    if (r.out.size() >= r.limit || r.pos + 1 >= r.capacity) return false;
    const int left_ctx = int(r.capacity - r.pos - 1), left_out = int(r.limit - r.out.size());
    const int most = left_out <= 1 ? 0 : std::min({r.m.c.width, left_ctx - 1, left_out - 1});
    SpecBlock<> b;
    b.start(r.pending);
    if (most > 0) r.m.draft(r.m.read_to(b, 0), most, b);
    ++r.n.steps;
    if (b.drafts() == 0) {
        r.m.held.push_back(r.pending);
        r.m.forwards.push_back(1);
        ++r.pos;
        r.pending = r.m.next(r.m.held);
        return true;
    }
    r.m.forwards.push_back(uint32_t(b.rows()));
    const auto path = old_walk(r, b, false);
    const uint32_t tail = r.m.next(r.m.read_to(b, path.back()));
    r.m.keep(b, path);
    const int a = int(path.size()) - 1;
    r.n.drafted += uint64_t(b.drafts());
    for (int j = 0; j < a; ++j) {
        const uint32_t t = b.tok[size_t(path[size_t(j) + 1])];
        if (r.ends(t)) {
            r.n.accepted += uint64_t(j);
            r.pending = t;
            r.pos += uint32_t(1 + j);
            return false;
        }
        r.out.push_back(t);
    }
    r.n.accepted += uint64_t(a);
    r.pos += uint32_t(1 + a);
    r.pending = tail;
    return true;
}

// NemoChonk and DeepSeek: the anchor is in the output, an end-of-sequence token never is, the state stops in front of it.
struct NemoRule : SpecRule {};
bool old_nemo(Run & r) {
    if (r.out.empty() || r.out.size() >= r.limit || r.pos >= r.capacity || r.ends(r.pending)) return false;
    const size_t left_out = r.limit - r.out.size(), left_ctx = r.capacity - r.pos;
    const int most = left_out > 1 && left_ctx > 1 ? int(std::min({size_t(r.m.c.width), left_out - 1, left_ctx - 1})) : 0;
    SpecBlock<> b;
    b.start(r.pending);
    if (most > 0) r.m.draft(r.m.read_to(b, 0), most, b);
    ++r.n.steps;
    r.m.forwards.push_back(uint32_t(b.rows()));
    std::vector<int> path{0};
    if (b.drafts() > 0) path = old_walk(r, b, true);
    const uint32_t bonus = r.m.next(r.m.read_to(b, path.back()));
    r.m.keep(b, path);
    r.pos += uint32_t(path.size());
    r.n.drafted += uint64_t(b.drafts());
    r.n.accepted += path.size() - 1;
    for (size_t j = 1; j < path.size(); ++j) r.out.push_back(b.tok[size_t(path[j])]);
    r.pending = bonus;
    if (r.ends(bonus)) return false;
    r.out.push_back(bonus);
    return r.out.size() < r.limit && r.pos < r.capacity;
}

// Qwen4: as above, but the end-of-sequence token is output, and drafts are not limited by max_tokens: the kept rows are cut.
struct QwenRule : SpecRule { static constexpr bool eos_in_output = true; };
bool old_qwen(Run & r, bool & done) {
    if (done) return false;
    SpecBlock<> b;
    b.start(r.pending);
    r.m.draft(r.m.read_to(b, 0), r.m.c.width, b);
    ++r.n.steps;
    auto path = old_walk(r, b, false);
    size_t m = path.size();
    const size_t had = r.out.size();
    Ids v;
    for (const int row : path) v.push_back(r.m.next(r.m.read_to(b, row)));
    for (size_t i = 0; i < m && r.out.size() < r.limit; ++i) {
        r.out.push_back(v[i]);
        if (r.ends(v[i])) { m = i + 1; break; }
    }
    m = std::max<size_t>(1, std::min(m, r.out.size() - had));
    path.resize(m);
    r.m.keep(b, path);
    r.pos += uint32_t(m);
    r.pending = r.out.back();
    done = r.out.size() >= r.limit || r.ends(r.out.back());
    return !done;
}

// MiniMax M3: the anchor joined the output after its forward, drafts were not limited by max_tokens, and a full context
// dropped the pending token.
struct MiniMaxRule : SpecRule { static constexpr bool anchor_in_output = false, eos_in_output = true; static constexpr size_t spare_context = 1; };
bool old_minimax(Run & r) {
    SpecBlock<> b;
    b.start(r.pending);
    const int most = std::min(r.m.c.width, int(r.capacity - r.pos) - 1);
    if (most > 0) r.m.draft(r.m.read_to(b, 0), most, b);
    const auto path = old_walk(r, b, false);
    const uint32_t tail = r.m.next(r.m.read_to(b, path.back()));
    bool done = false;
    for (size_t j = 0; j < path.size() && !done; ++j) {
        const uint32_t t = b.tok[size_t(path[j])];
        r.out.push_back(t);
        done = r.ends(t) || r.out.size() >= r.limit;
    }
    r.m.keep(b, path);
    r.pos += uint32_t(path.size());
    r.pending = tail;
    return !done && r.pos + 1 < r.capacity;
}

// Inkling 2: as Qwen4, but the state ran on past the end of the answer, and two positions stay free.
struct InklingRule : SpecRule { static constexpr bool eos_in_output = true; static constexpr size_t spare_context = 2; };
bool old_inkling(Run & r) {
    const int room = int(r.capacity) - int(r.pos) - 1;
    if (room <= 1) return false;
    SpecBlock<> b;
    b.start(r.pending);
    const int most = std::min(r.m.c.width, room - 1);
    if (most > 0) r.m.draft(r.m.read_to(b, 0), most, b);
    const auto path = old_walk(r, b, false);
    const uint32_t tail = r.m.next(r.m.read_to(b, path.back()));
    r.m.keep(b, path);
    r.pos += uint32_t(path.size());
    bool done = false;
    auto emit = [&](uint32_t t) { r.out.push_back(t); done = r.ends(t) || r.out.size() >= r.limit; };
    for (size_t j = 1; j < path.size() && !done; ++j) emit(b.tok[size_t(path[j])]);
    r.pending = tail;
    if (!done) emit(tail);
    return !done;
}

// the texts agree; only an answer that fills the context may end one token apart
void same_text(const Run & a, const Run & b, const std::string & what) {
    const size_t n = std::min(a.out.size(), b.out.size());
    expect(std::equal(a.out.begin(), a.out.begin() + long(n), b.out.begin()), what + ": output");
    const bool full = std::max(a.pos, b.pos) + 2 >= a.capacity;
    expect(a.out.size() == b.out.size() || (full && a.out.size() + b.out.size() == 2 * n + 1), what + ": length");
}

void compare(const Run & a, const Run & b, const std::string & what, bool counters = true, bool forwards = true) {
    expect(a.out == b.out, what + ": output");
    expect(a.m.held == b.m.held, what + ": model state");
    expect(a.pos == b.pos, what + ": position");
    expect(a.pending == b.pending, what + ": pending token");
    if (forwards) expect(a.m.forwards == b.m.forwards, what + ": rows of every forward");
    if (counters)
        expect(a.n.steps == b.n.steps && a.n.drafted == b.n.drafted && a.n.accepted == b.n.accepted, what + ": statistics");
}

// Every rule: the state ends at the position, commit() and the statistics count the same drafts.
void aligned(const Run & r, const std::string & what) {
    expect(r.m.held.size() == r.pos, what + ": the state ends at the position");
    expect(r.committed == r.n.accepted, what + ": commit and statistics agree");
}

// The old state may hold rows past the end of the answer; up to there the two are the same.
void trim(Run & old) { if (old.m.held.size() > old.pos) old.m.held.resize(old.pos); }

void old_against_new() {
    std::mt19937_64 rng(20);
    for (int k = 0; k < 6000 && failures < 20; ++k) {
        Script c;
        c.seed = rng();
        c.sampled = rng() % 2;
        c.tree = rng() % 2;
        c.eos_every = std::vector<int>{0, 8, 40}[rng() % 3];
        c.quality = std::vector<int>{0, 50, 90, 100}[rng() % 4];
        c.width = std::vector<int>{0, 1, 2, 6, 15}[rng() % 5];
        const size_t limit = 1 + rng() % 60, capacity = 7 + rng() % 60;
        const bool ignore = rng() % 4 == 0;
        const std::string what = "case " + std::to_string(k);
        {
            Run a = begin(c, limit, capacity, ignore, false, false), b = a;
            while (old_muse(a)) {}
            run_new<MuseRule>(b);
            trim(a);
            compare(a, b, what + " muse");
            aligned(b, what + " muse");
            // plain decoding of the same request gives the same text
            Run p = begin(c, limit, capacity, ignore, false, false);
            p.m.c.width = 0;
            run_new<MuseRule>(p);
            expect(p.out == b.out, what + " muse: text without drafts");
        }
        {
            Run a = begin(c, limit, capacity, ignore, true, false), b = a;
            while (old_nemo(a)) ++a.calls;
            run_new<NemoRule>(b);
            compare(a, b, what + " nemochonk");
            aligned(b, what + " nemochonk");
            expect(a.calls == b.calls, what + " nemochonk: the step that ends the answer says so");
            expect(b.emitted + 1 == b.out.size() || b.out.empty(), what + " nemochonk: every token reported once");
        }
        {
            Run a = begin(c, limit, capacity, ignore, false, true), b = a;
            while (old_minimax(a)) {}
            run_new<MiniMaxRule>(b);
            same_text(a, b, what + " minimax");
            aligned(b, what + " minimax");
            expect(b.out.size() >= a.out.size(), what + " minimax: no token lost");
            Run p = begin(c, limit, capacity, ignore, false, true);
            p.m.c.width = 0;
            run_new<MiniMaxRule>(p);
            expect(p.out == b.out, what + " minimax: text without drafts");
        }
        {
            Run a = begin(c, limit, capacity, ignore, true, true), b = a;
            if (a.out.size() < limit && !a.ends(a.pending)) while (old_inkling(a)) {}
            run_new<InklingRule>(b);
            same_text(a, b, what + " inkling2");
            aligned(b, what + " inkling2");
            Run p = begin(c, limit, capacity, ignore, true, true);
            p.m.c.width = 0;
            run_new<InklingRule>(p);
            expect(p.out == b.out, what + " inkling2: text without drafts");
            // however the answer ends, the state holds all of it but the last token: the next turn continues from there
            expect(b.m.held.size() + 1 == 5 + b.out.size(), what + " inkling2: state at the end of the answer");
        }
        {   // no context limit here: Qwen4 sizes the answer before it starts
            Run a = begin(c, limit, 1000, ignore, true, true), b = a;
            bool done = a.out.size() >= limit || a.ends(a.pending);
            while (old_qwen(a, done)) {}
            run_new<QwenRule>(b, true);
            compare(a, b, what + " qwen4", /*counters=*/false, /*forwards=*/false);
            expect(a.n.steps == b.n.steps, what + " qwen4: steps");
        }
    }
}

// Slots of different lengths in one batched step give what each gives alone, also when the context or max_tokens ends one early.
void batched_against_single() {
    std::mt19937_64 rng(21);
    int full = 0, stopped = 0;
    for (int k = 0; k < 2000 && failures < 20; ++k) {
        std::vector<Run> slots, alone;
        for (int i = 0; i < 1 + int(rng() % 4); ++i) {
            Script c;
            c.seed = rng();
            c.sampled = rng() % 2;
            c.eos_every = std::vector<int>{0, 8, 40}[rng() % 3];
            c.quality = std::vector<int>{0, 50, 90, 100}[rng() % 4];
            c.width = std::vector<int>{0, 1, 2, 6, 15}[rng() % 5];
            slots.push_back(begin(c, 1 + rng() % 60, 7 + rng() % 60, rng() % 4 == 0, false, false));
            alone.push_back(slots.back());
            while (old_muse(alone.back())) {}
            trim(alone.back());
        }
        while (batched_step<MuseRule>(slots)) {}
        for (size_t i = 0; i < slots.size(); ++i) {
            const std::string what = "batch " + std::to_string(k) + " slot " + std::to_string(i);
            compare(alone[i], slots[i], what);
            aligned(slots[i], what);
            full += slots[i].pos + 1 >= slots[i].capacity && slots[i].out.size() < slots[i].limit;
            stopped += slots[i].ends(slots[i].pending);
        }
    }
    expect(full > 100 && stopped > 100, "the batched runs reach full contexts and end-of-sequence tokens");
}

// one step on a hand-written block: want = the model's token after each row
struct Fixed {
    SpecBlock<> give;
    Ids want;
    int width = 8;
    bool ignore = false;
    int budget_seen = -1, plain_calls = 0, targets = 0;
    std::vector<int> path = {};
    bool ends(uint32_t t) const { return t == kEos && !ignore; }
    void begin() {}
    int depth() const { return width; }
    bool draft(int budget, SpecBlock<> & b) {
        budget_seen = budget;
        const int n = std::min(budget, give.drafts());
        b.append(give.tok.begin() + 1, give.tok.begin() + 1 + n);
        if (!give.chain()) b.parent.assign(give.parent.begin(), give.parent.begin() + 1 + n);
        return n > 0;
    }
    uint32_t plain(uint32_t) { ++plain_calls; return want[0]; }
    void verify(SpecBlock<> &) {}
    uint32_t target(const SpecBlock<> &, int row, int depth) { expect(depth == targets++, "one target call per path row, in order"); return want[size_t(row)]; }
    void commit(const SpecBlock<> &, const SpecWalk<> & w) { path = w.path; }
    void emitted(const uint32_t *, size_t) {}
};

struct Step { Ids out; uint32_t pending = 5, pos = 10; size_t limit = 100, capacity = 100; SpecCounters n; bool more = false; };
template <class Rule> Step step(Fixed & f, Step s = {}) {
    if (Rule::anchor_in_output && s.out.empty()) s.out = {s.pending};
    f.give.tok[0] = s.pending;
    SpecRunner<Rule> runner;
    s.more = runner.advance({s.out, s.pending, s.pos, s.limit, s.capacity}, s.n, f);
    return s;
}

void edges() {
    {
        Fixed f{{{5, 6, 7, 8}, {}}, {6, 7, 8, 9}};
        const Step s = step<NemoRule>(f);
        expect(s.more && s.out == Ids{5, 6, 7, 8, 9} && s.pending == 9 && s.pos == 14, "chain: full accept");
        expect(s.n.steps == 1 && s.n.drafted == 3 && s.n.accepted == 3, "chain: full accept, counted");
    }
    {
        Fixed f{{{5, 6, 7, 8}, {}}, {4, 7, 8, 9}};
        const Step s = step<NemoRule>(f);
        expect(s.more && s.out == Ids{5, 4} && s.pos == 11 && s.n.accepted == 0, "chain: full reject keeps the anchor and the model's token");
        Fixed g{{{5, 6, 7, 8}, {}}, {4, 7, 8, 9}};
        const Step t = step<MuseRule>(g);
        expect(t.more && t.out == Ids{5} && t.pending == 4 && t.pos == 11, "chain: full reject, the anchor added by the step");
    }
    {   // 0 -> 2 -> 4, siblings 1, 3
        Fixed f{{{5, 6, 7, 8, 9}, {-1, 0, 0, 2, 2}}, {7, 1, 9, 1, 3}};
        const Step s = step<NemoRule>(f);
        expect(f.path == std::vector<int>{0, 2, 4} && s.out == Ids{5, 7, 9, 3} && s.n.drafted == 4 && s.n.accepted == 2, "tree: a path off the first branch");
    }
    {   // end of sequence inside the accepted run
        const Fixed base{{{5, 6, kEos, 8}, {}}, {6, kEos, 8, 9}};
        Fixed f = base;
        Step s = step<NemoRule>(f);
        expect(!s.more && s.out == Ids{5, 6} && s.pending == kEos && s.pos == 12 && f.path.size() == 2, "eos draft: not output, the state ends in front of it");
        f = base;
        s = step<QwenRule>(f);
        expect(!s.more && s.out == Ids{5, 6, kEos} && s.pos == 12, "eos draft: output when the rule says so");
        f = base;
        s = step<MuseRule>(f);
        expect(s.more && s.out == Ids{5, 6} && s.pending == kEos && s.pos == 12 && f.path.size() == 2 && s.n.accepted == 1, "eos draft: the anchor added by the step, all stop in front of it");
        f = base;
        f.ignore = true;
        s = step<NemoRule>(f);
        expect(s.more && s.out == Ids{5, 6, kEos, 8, 9}, "ignore_eos: the token is one like the others");
    }
    {   // limits
        Fixed f{{{5, 6, 7, 8}, {}}, {6, 7, 8, 9}};
        Step at;
        at.limit = 3;
        Step s = step<NemoRule>(f, at);
        expect(f.budget_seen == 1 && !s.more && s.out == Ids{5, 6, 7} && s.pos == 12, "count: two tokens left leave one draft");
        f.targets = 0; f.budget_seen = -1;
        at.limit = 2;
        s = step<NemoRule>(f, at);
        expect(f.budget_seen == -1 && f.plain_calls == 1 && !s.more && s.out == Ids{5, 6}, "count: the last token is a plain step");
        at.limit = 100; at.capacity = 12;
        s = step<NemoRule>(f, at);
        expect(f.budget_seen == 1 && !s.more && s.pos == 12, "context: the block fills the last position");
        f.targets = 0;
        s = step<MuseRule>(f, at);
        expect(f.plain_calls == 2 && s.more && s.pos == 11, "context: one position stays free");
        s = step<MuseRule>(f, s);
        expect(!s.more && s.out == Ids{5, 6} && s.pos == 11, "context: the pending token is still output");
        at.capacity = 100; at.limit = 1;
        s = step<MuseRule>(f, at);
        expect(!s.more && s.out == Ids{5}, "count 1: the anchor ends the answer without a forward");
        for (const int cap : {0, 1}) {
            Fixed g{{{5, 6, 7, 8}, {}}, {6, 7, 8, 9}};
            g.width = cap;
            s = step<NemoRule>(g);
            expect(s.n.drafted == uint64_t(cap) && g.plain_calls == 1 - cap && s.out.size() == size_t(2 + cap), "a cap of 0 or 1 drafts");
        }
    }
    {   // calls past the end change nothing
        Fixed f{{{5, 6}, {}}, {6, 7}};
        Step at;
        at.limit = 0;
        Step s = step<MuseRule>(f, at);
        expect(!s.more && s.out.empty() && s.n.steps == 0, "count 0: no output");
        at.limit = 1;
        s = step<MuseRule>(f, step<MuseRule>(f, at));
        expect(!s.more && s.out == Ids{5} && s.n.steps == 0, "a full answer stays as it is");
        Ids out{5};
        uint32_t pending = 5, pos = 10;
        for (const size_t cap : {size_t(0), size_t(9), size_t(10), size_t(11), size_t(12)})
            expect(SpecRunner<MuseRule>::budget({out, pending, pos, 100, cap}, 8) == 0, "budget: a context that is full or smaller than the position");
        expect(SpecRunner<MuseRule>::budget({out, pending, pos, 100, 13}, 8) == 1, "budget: room for one draft");
    }
    {   // a finished answer runs nothing
        Fixed f{{{5, 6}, {}}, {6, 7}};
        Step at;
        at.pending = kEos;
        at.out = {5};
        const Step s = step<NemoRule>(f, at);
        expect(!s.more && s.n.steps == 0 && s.out == Ids{5}, "a pending end-of-sequence token ends the answer");
    }
}

void parts() {
    expect(draft_budget(8, 1, 50) == 0 && draft_budget(8, 0, 50) == 0 && draft_budget(8, 50, 1) == 0 && draft_budget(8, 50, 0) == 0, "budget: nothing left");
    expect(draft_budget(8, 4, 50) == 3 && draft_budget(8, 50, 4) == 3 && draft_budget(2, 50, 50) == 2 && draft_budget(-1, 50, 50) == 0, "budget: the smallest limit");
}
}  // namespace

int main() {
    old_against_new();
    batched_against_single();
    edges();
    parts();
    std::printf(failures ? "SPEC_RUNNER_FAIL\n" : "SPEC_RUNNER_PASS\n");
    return failures ? 1 : 0;
}
