#pragma once
// One speculative decode step, shared by the engines: open the step -> draft budget -> draft -> verify -> walk the accepted
// path -> commit -> output, end-of-sequence, limits and statistics. Host only, no GPU code; every hook is a direct call.
//
// The engine gives a SpecRule (what its output and its state hold) and an Ops object (what only it can do):
//   bool ends(tok)                      tok ends the answer (false under ignore_eos)
//   void begin()                        the step runs: called once, after the stop checks
//   int  depth()                        drafts wanted this step, before the limits (0: a plain step)
//   bool draft(budget, block)           appends 1 .. budget drafts to block (a chain, or a tree with parents); false: none.
//                                       With several drafters the first that has one wins: return a(n, block) || b(n, block)
//                                       More drafts than the answer has room for are allowed (the walk cuts the path), more
//                                       than the context has room for are not
//   Tok  plain(anchor)                  no drafts: run the anchor alone, commit it, return the model's next token
//   void verify(block)                  run the block. A drafter that leaves its tokens on the device fills them in here
//   Tok  target(block, row, depth)      the model's token after `row`, `depth` accepted drafts down the path. Called once per
//                                       path row, root first, so a draw may use a random stream or a growing history
//   void commit(block, walk)            keep the rows walk.path (K/V, recurrent state), feed the drafter, record the width
//   void emitted(tokens, n)             the tokens this step added to the output after commit (n may be 0)
// A batched step uses the same parts per slot: open, draft_budget, walk, settle.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tqllm::spec {

// What the output and the state of a sequence hold. An engine derives from this and hides what differs.
struct SpecRule {
    // true: the pending token (the anchor of the next step) is in the output already; false: the step that reads it adds it
    static constexpr bool anchor_in_output = true;
    // the end-of-sequence token is part of the output
    static constexpr bool eos_in_output = false;
    // context positions a step leaves unused
    static constexpr size_t spare_context = 0;
};

struct SpecCounters {
    uint64_t steps = 0, drafted = 0, accepted = 0;
};

// A verify block: row 0 is the anchor. Without parents row i follows row i - 1; with parents every parent is an earlier row
// and siblings hold different tokens.
template <class Tok = uint32_t>
struct SpecBlock {
    std::vector<Tok> tok;
    std::vector<int> parent;  // empty: a chain

    void start(Tok anchor) { tok.assign(1, anchor); parent.clear(); }
    int rows() const { return int(tok.size()); }
    int drafts() const { return rows() - 1; }
    bool chain() const { return parent.empty(); }
    template <class It> void append(It first, It last) { tok.insert(tok.end(), first, last); }
    // the row that continues `row` with token t, or -1
    int child(int row, Tok t) const {
        if (chain()) return row + 1 < rows() && tok[size_t(row) + 1] == t ? row + 1 : -1;
        for (int c = row + 1; c < rows(); ++c)
            if (parent[size_t(c)] == row && tok[size_t(c)] == t) return c;
        return -1;
    }
};

// The accepted path: rows from the anchor down, and the model's token after the last one.
template <class Tok = uint32_t>
struct SpecWalk {
    std::vector<int> path{0};
    Tok next = 0;
    int rows() const { return int(path.size()); }
    int accepted() const { return rows() - 1; }
};

// One sequence, as the runner sees it. limit: tokens the answer may have; capacity: context positions.
template <class Tok = uint32_t>
struct SpecSeq {
    std::vector<Tok> & out;
    Tok & pending;
    uint32_t & pos;  // position of the anchor. The runner moves it: an engine that keeps its own position passes a copy
    size_t limit, capacity;
};

// Drafts a step may verify: every accepted draft and the token after them must fit the answer (left_out tokens) and the
// block must fit the context (left_context positions).
inline int draft_budget(int want, size_t left_out, size_t left_context) {
    if (want <= 0 || left_out <= 1 || left_context <= 1) return 0;
    return int(std::min({size_t(want), left_out - 1, left_context - 1}));
}

template <class Rule, class Tok = uint32_t>
class SpecRunner {
public:
    using Block = SpecBlock<Tok>;
    using Walk = SpecWalk<Tok>;
    using Seq = SpecSeq<Tok>;

    // Before a step: false when the answer is complete. Adds the anchor to the output when the rule says the step does.
    template <class Ops>
    static bool open(Seq & s, const Ops & ops) {
        if constexpr (Rule::anchor_in_output) {
            return !s.out.empty() && has_room(s) && !ops.ends(s.pending);
        } else {
            const bool end = ops.ends(s.pending);
            if ((!end || Rule::eos_in_output) && left(s) > 0) s.out.push_back(s.pending);
            return !end && has_room(s);
        }
    }

    static int budget(const Seq & s, int want) {
        return draft_budget(want, left(s), left_context(s));
    }

    // Follows the model's own tokens down the block. The path holds no more rows than the answer has tokens left, but always the
    // anchor's, and it stops in front of an end-of-sequence token: state, position and counters end where the output ends.
    template <class Ops>
    static void walk(const Seq & s, const Block & block, Ops & ops, Walk & w) {
        const size_t most = std::max<size_t>(1, left(s));
        w.path.assign(1, 0);
        for (int row = 0;;) {
            w.next = ops.target(block, row, w.accepted());
            if (w.path.size() >= most || ops.ends(w.next)) return;
            if ((row = block.child(row, w.next)) < 0) return;
            w.path.push_back(row);
        }
    }

    // After the commit: output, next anchor, position and counters. False when the answer is complete.
    template <class Ops>
    static bool settle(Seq & s, const Block & block, const Walk & w, Ops & ops, SpecCounters & n) {
        const size_t had = s.out.size();
        for (int k = 1; k < w.rows(); ++k) s.out.push_back(block.tok[size_t(w.path[size_t(k)])]);
        s.pending = w.next;
        bool end = false;
        if constexpr (Rule::anchor_in_output) {
            end = ops.ends(w.next);
            if ((!end || Rule::eos_in_output) && left(s) > 0) s.out.push_back(w.next);  // 0: a full answer's last step
        }
        s.pos += uint32_t(w.rows());
        ++n.steps;
        n.drafted += uint64_t(block.drafts());
        n.accepted += uint64_t(w.accepted());
        ops.emitted(s.out.data() + had, s.out.size() - had);
        return !end && (!Rule::anchor_in_output || has_room(s));
    }

    // One step of one sequence. False when the answer is complete.
    template <class Ops>
    bool advance(Seq s, SpecCounters & n, Ops && ops) {
        if (!open(s, ops)) return false;
        ops.begin();
        block_.start(s.pending);
        const int most = budget(s, ops.depth());
        if (most <= 0 || !ops.draft(most, block_)) block_.start(s.pending);
        if (block_.rows() < 2) {
            walk_.path.assign(1, 0);
            walk_.next = ops.plain(s.pending);
        } else {
            ops.verify(block_);
            walk(s, block_, ops, walk_);
            ops.commit(block_, walk_);
        }
        return settle(s, block_, walk_, ops, n);
    }

private:
    static size_t left(const Seq & s) { return s.limit > s.out.size() ? s.limit - s.out.size() : 0; }
    static size_t left_context(const Seq & s) {
        const size_t used = size_t(s.pos) + Rule::spare_context;
        return s.capacity > used ? s.capacity - used : 0;
    }
    static bool has_room(const Seq & s) { return left(s) > 0 && left_context(s) > 0; }

    Block block_;  // reused from step to step
    Walk walk_;
};

}  // namespace tqllm::spec
