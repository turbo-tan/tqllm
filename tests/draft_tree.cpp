// Unit tests for the drafter's tree selectors (src/spec/draft_tree.*): the chain the engine drafts today and the
// TensorFold-style best-first tree, with the score knobs the tree sweeps use. No CUDA, no MLX.
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "dflash_tree_policy.hpp"
#include "draft_tree.hpp"

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
void expect_tree(const tqllm::DraftTree& tree, const std::vector<uint32_t>& tokens, const std::vector<int32_t>& parents,
                 const std::vector<float>& scores, const char* what) {
    if (tree.tokens != tokens || tree.parents != parents || tree.scores.size() != scores.size()) {
        std::printf("FAIL %s: tree shape\n", what);
        ++failures;
        return;
    }
    for (size_t i = 0; i < scores.size(); ++i)
        if (std::fabs(tree.scores[i] - scores[i]) > 1e-5f) {
            std::printf("FAIL %s: score %zu got %.6f want %.6f\n", what, i, tree.scores[i], scores[i]);
            ++failures;
            return;
        }
}

struct Fixture {
    int positions = 0;
    int topk = 0;
    int rank = 1;
    int vocab = 1;
    std::vector<uint32_t> tokens;   // [positions * topk]
    std::vector<float> unary;       // [positions * topk]
    std::vector<float> gate;        // [positions * rank]
    std::vector<float> successor;   // [positions * topk * rank]
    std::vector<float> predecessor; // [vocab * rank]
    int predecessor_calls = 0;

    Fixture(int positions, int topk, int rank, int vocab) : positions(positions), topk(topk), rank(rank), vocab(vocab) {
        tokens.resize(size_t(positions) * topk);
        unary.assign(size_t(positions) * topk, 0.0f);
        gate.assign(size_t(positions) * rank, 0.0f);
        successor.assign(size_t(positions) * topk * rank, 0.0f);
        predecessor.assign(size_t(vocab) * rank, 0.0f);
        for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = uint32_t(i);
    }
    void token_ids(std::vector<uint32_t> ids) { tokens = std::move(ids); }
    tqllm::DraftLattice lattice() {
        tqllm::DraftLattice l;
        l.positions = positions;
        l.topk = topk;
        l.rank = rank;
        l.tokens = tokens.data();
        l.unary = unary.data();
        l.gate = gate.data();
        l.successor = successor.data();
        l.predecessor = &Fixture::predecessor_row;
        l.context = this;
        return l;
    }
    static const float* predecessor_row(void* context, uint32_t token) {
        auto& fixture = *static_cast<Fixture*>(context);
        ++fixture.predecessor_calls;
        return fixture.predecessor.data() + size_t(token) * fixture.rank;
    }
};

// The chain keeps the target head's best candidate at every position: unary 2,0 then 1,0 then 3,0 with no edge.
void test_chain_follows_the_unary_argmax() {
    Fixture f(3, 2, 1, 2);
    f.unary = {2, 0, 1, 0, 3, 0};
    tqllm::DraftTreeOptions o;
    o.edge = 0;
    o.tau = 1;
    const auto tree = tqllm::chain_tree(f.lattice(), /*anchor=*/0, o);
    expect_tree(tree, {0, 2, 4}, {-1, 0, 1}, {-0.126928f, -0.440190f, -0.488777f}, "chain follows the unary argmax");
}

// Two positions, two kept candidates, no edge: the root offers both candidates, the better one expands, and the two
// dead-end siblings fill the budget in score order.
void test_best_first_builds_the_expected_tree() {
    Fixture f(2, 2, 1, 4);
    f.unary = {2, 0, 3, 0};
    f.tokens = {10, 11, 20, 21};
    tqllm::DraftTreeOptions o;
    o.nodes = 4;
    o.children = 2;
    o.edge = 0;
    o.tau = 1;
    const auto tree = tqllm::best_first_tree(f.lattice(), /*anchor=*/0, o);
    expect_tree(tree, {10, 20, 11, 20}, {-1, 0, -1, 2}, {-0.126928f, -0.175515f, -2.126928f, -2.175515f},
                "best_first builds the expected tree");
}

// With one child and one node per position the search is the chain, bit for bit.
void test_best_first_with_one_child_is_the_chain() {
    Fixture f(3, 3, 2, 6);
    f.unary = {0.5f, 1.5f, -0.5f, 2.0f, 0.1f, 0.3f, -1.0f, 0.0f, 1.0f};
    for (int p = 0; p < 3; ++p) {
        f.gate[size_t(p) * 2] = 1.0f;
        f.gate[size_t(p) * 2 + 1] = 0.5f;
        for (int c = 0; c < 3; ++c)
            for (int r = 0; r < 2; ++r) f.successor[(size_t(p) * 3 + c) * 2 + r] = 0.25f * float(p + c + r);
    }
    for (int t = 0; t < 6; ++t)
        for (int r = 0; r < 2; ++r) f.predecessor[size_t(t) * 2 + r] = 0.1f * float(t + r);
    tqllm::DraftTreeOptions o;
    o.edge = 0.7f;
    const auto chain = tqllm::chain_tree(f.lattice(), 1, o);
    o.children = 1;
    o.nodes = 3;
    const auto best_first = tqllm::best_first_tree(f.lattice(), 1, o);
    expect(chain.tokens == best_first.tokens && chain.parents == best_first.parents &&
               chain.scores.size() == best_first.scores.size(),
           "one child is the chain");
    bool scores_equal = chain.scores.size() == best_first.scores.size();
    for (size_t i = 0; scores_equal && i < chain.scores.size(); ++i)
        scores_equal = std::fabs(chain.scores[i] - best_first.scores[i]) <= 1e-6f;
    expect(scores_equal, "one child keeps the chain's scores");
}

// Equal scores: the lower token first, then its sibling, and the rest in the same order.
void test_ties_break_by_token() {
    Fixture f(1, 2, 1, 4);
    f.tokens = {7, 3};
    tqllm::DraftTreeOptions o;
    o.nodes = 2;
    o.children = 2;
    o.edge = 0;
    const auto tree = tqllm::best_first_tree(f.lattice(), 0, o);
    expect_tree(tree, {3, 7}, {-1, -1}, {-0.693147f, -0.693147f}, "ties break by token");
}

// unary_weight scales the unary logit against the edge: 0.44 turns a unary pick into an edge pick.
void test_unary_weight_and_edge_move_the_pick() {
    Fixture f(1, 2, 1, 4);
    f.unary = {10.0f, 0.0f};
    f.gate = {1.0f};
    f.successor = {0.0f, 1.0f};  // candidate 0 has no edge, candidate 1 has edge 1
    f.predecessor = {1.0f, 1.0f, 1.0f, 1.0f};
    tqllm::DraftTreeOptions o;
    o.nodes = 1;
    o.children = 2;
    o.edge = 1.2f;
    o.tau = 1;
    const auto anchored = tqllm::best_first_tree(f.lattice(), 0, o);
    expect_tree(anchored, {f.tokens[0]}, {-1}, {-0.000151f}, "the unary logit keeps the pick");
    o.unary_weight = 0.1f;
    const auto edge_first = tqllm::best_first_tree(f.lattice(), 0, o);
    expect_tree(edge_first, {f.tokens[1]}, {-1}, {-0.598139f}, "unary_weight 0.1 hands the pick to the edge");
}

// Structural invariants on a pseudo-random lattice: parent-closed rows, at most `children` siblings, depth within the
// lattice, at most `nodes` rows, deterministic, and the predecessor table is read once per expansion, not copied.
void test_structure_on_a_random_lattice() {
    Fixture f(10, 16, 8, 50);
    uint32_t state = 12345;
    auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return float((state >> 8) % 2000) / 1000.0f - 1.0f;
    };
    for (auto& value : f.unary) value = 3.0f * next();
    for (auto& value : f.gate) value = next();
    for (auto& value : f.successor) value = next();
    for (auto& value : f.predecessor) value = next();
    for (auto& token : f.tokens) {
        state = state * 1664525u + 1013904223u;
        token = (state >> 8) % 50;
    }
    tqllm::DraftTreeOptions o;
    o.nodes = 15;
    o.children = 4;
    o.edge = 0.6f;
    o.tau = 1.5f;
    f.predecessor_calls = 0;
    const auto tree = tqllm::best_first_tree(f.lattice(), 3, o);
    const int expansions = f.predecessor_calls;
    expect(int(tree.tokens.size()) <= o.nodes, "random tree within the node budget");
    expect(!tree.tokens.empty(), "random tree is not empty");
    std::vector<int> depth(tree.tokens.size(), 0);
    std::vector<int> child_count(tree.tokens.size() + 1, 0);  // the last slot counts the root's children
    for (size_t row = 0; row < tree.tokens.size(); ++row) {
        const int parent = tree.parents[row];
        expect(parent >= -1 && parent < int(row), "random tree is parent-closed");
        if (parent < 0) {
            ++child_count[tree.tokens.size()];
            depth[row] = 0;
        } else {
            ++child_count[size_t(parent)];
            depth[row] = depth[size_t(parent)] + 1;
        }
        expect(depth[row] < f.positions, "random tree depth within the lattice");
    }
    for (int count : child_count) expect(count <= o.children, "random tree siblings within the budget");
    expect(expansions <= int(tree.tokens.size()) + 1, "one predecessor row per expansion");
    const auto again = tqllm::best_first_tree(f.lattice(), 3, o);
    expect(again.tokens == tree.tokens && again.parents == tree.parents, "random tree is deterministic");
}

// A budget past the frontier's end stops at the frontier, and the root anchor feeds every expansion.
void test_budget_past_the_frontier_stops() {
    Fixture f(2, 2, 1, 4);
    f.unary = {0.0f, 0.0f, 0.0f, 0.0f};
    tqllm::DraftTreeOptions o;
    o.nodes = 63;
    o.children = 2;
    o.edge = 0;
    const auto tree = tqllm::best_first_tree(f.lattice(), 0, o);
    expect(tree.tokens.size() == 6, "budget past the frontier stops at the reachable rows");
}

void test_invalid_arguments_are_rejected() {
    Fixture f(2, 2, 1, 4);
    tqllm::DraftTreeOptions o;
    auto thrown = [](auto&& call) {
        try {
            call();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    expect(thrown([&] { auto l = f.lattice(); l.positions = 0; tqllm::best_first_tree(l, 0, o); }),
           "zero positions rejected");
    expect(thrown([&] { auto l = f.lattice(); l.topk = 17; tqllm::best_first_tree(l, 0, o); }), "topk past 16 rejected");
    expect(thrown([&] { auto l = f.lattice(); l.predecessor = nullptr; tqllm::best_first_tree(l, 0, o); }),
           "missing predecessor rejected");
    expect(thrown([&] { auto l = f.lattice(); tqllm::best_first_tree(l, 0, {.nodes = 0}); }), "zero nodes rejected");
    expect(thrown([&] { auto l = f.lattice(); tqllm::best_first_tree(l, 0, {.children = 0}); }),
           "zero children rejected");
    expect(thrown([&] { auto l = f.lattice(); tqllm::best_first_tree(l, 0, {.tau = 0.0f}); }), "zero tau rejected");
    expect(thrown([&] { auto l = f.lattice(); tqllm::best_first_tree(l, 0, {.children = 3}); }),
           "more children than candidates rejected");
}

void test_selector_registry() {
    expect(tqllm::draft_tree_selector("chain") == &tqllm::chain_tree, "chain is registered");
    expect(tqllm::draft_tree_selector("best_first") == &tqllm::best_first_tree, "best_first is registered");
    expect(tqllm::draft_tree_selector("nope") == nullptr, "unknown selector is null");
}
}  // namespace

void test_dspine_dense_lattice() {
    const uint32_t tokens[]={10,11,20,21};
    const float scores[]={5,-5,5,-5,0,8,7,0};
    tqllm::DraftLattice l;l.positions=2;l.topk=2;l.tokens=tokens;l.dense_scores=scores;
    tqllm::DraftTreeOptions o;o.nodes=3;o.children=2;o.edge=0;o.unary_weight=0;
    const auto chain=tqllm::chain_tree(l,99,o);
    expect(chain.tokens==std::vector<uint32_t>{10,21},"DSpine chain follows conditional predecessor scores");
    const auto tree=tqllm::best_first_tree(l,99,o);
    expect(tree.tokens==std::vector<uint32_t>{10,21,20},"DSpine tree ranks complete conditional logits");
    expect(tree.parents==std::vector<int32_t>{-1,0,0},"DSpine tree preserves parent links");
}

void test_dflash_tree_policy() {
    using tqllm::Dflash2TreeDecision;
    using tqllm::Dflash2TreePolicy;

    Dflash2TreePolicy pol;
    pol.begin(512);

    float low_p[16]{1.0f, 0.50f, 0.20f, 0.25f, 0.12f, 0.10f, 0.12f, 0.08f,
                    0.02f, 0.02f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
    float high_p[16]{1.0f, 0.90f, 0.85f, 0.80f, 0.75f, 0.70f, 0.65f, 0.60f,
                     0.55f, 0.50f, 0.45f, 0.40f, 0.35f, 0.30f, 0.25f, 0.20f};

    // 1. Cold-start probing with real warmup -> capture -> replay exclusion (ms <= 0 excluded).
    const Dflash2TreeDecision p0 = pol.choose(low_p, 16, nullptr, 0, 24, 16);
    expect(p0.n == 16 && p0.use_tree, "tree_policy: cold probe starts with wide bucket 16");
    pol.record(16, 0.0, true);  // warmup
    pol.record(16, 0.0, true);  // graph capture
    expect(!pol.has_time(16), "tree_policy: warmup and capture steps do not pollute timing");
    pol.record(16, 35.0, true);  // steady-state replay
    expect(pol.has_time(16), "tree_policy: first replay records wide timing");

    const Dflash2TreeDecision p1 = pol.choose(low_p, 16, nullptr, 0, 24, 16);
    expect(p1.n == 8 && p1.use_tree, "tree_policy: cold probe next measures narrow bucket 8");
    pol.record(8, 0.0, true);   // warmup
    pol.record(8, 0.0, true);   // graph capture
    pol.record(8, 28.0, true);  // steady-state replay
    expect(pol.has_time(8), "tree_policy: first replay records narrow timing");
    // Probe steps must not bias wide_ema before steady-state selection begins.
    expect(pol.preferred_chain_width(15) == 15, "tree_policy: probe steps do not bias wide_ema");

    // 2. Steep 3090-like timing (28 ms @ n=8 vs 35 ms @ n=16): low-prob prose picks <= 8, high-prob code picks 16.
    const Dflash2TreeDecision d_low = pol.choose(low_p, 16, nullptr, 0, 24, 16);
    expect(d_low.use_tree && d_low.n <= 8, "tree_policy: low-prob tail stays inside narrow NCOL=8 regime");
    const Dflash2TreeDecision d_high = pol.choose(high_p, 16, nullptr, 0, 24, 16);
    expect(d_high.use_tree && d_high.n == 16, "tree_policy: high-prob tail expands to wide n=16");

    // 3. Tile-boundary chain comparison: evaluates all eligible buckets (incl. intermediate n=12) vs branching tree.
    const Dflash2TreeDecision d_tile_hi = pol.choose(high_p, 16, high_p, 16, 6, 16);
    expect(!d_tile_hi.use_tree && d_tile_hi.n == 16, "tree_policy: high-prob tile boundary picks tile-crossing chain");
    {
        Dflash2TreePolicy mid12;
        mid12.begin(512);
        mid12.record(8, 28.0, true);
        mid12.record(12, 30.0, true);
        mid12.record(16, 35.0, true);
        const Dflash2TreeDecision d12 = mid12.choose(high_p, 16, high_p, 16, 6, 16);
        expect(!d12.use_tree && d12.n == 12, "tree_policy: tile-crossing chain evaluates intermediate bucket 12");
    }
    float ch_lo[16]{1.0f, 0.50f, 0.25f, 0.12f, 0.05f, 0.02f, 0.01f, 0.005f,
                    0.002f, 0.001f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const Dflash2TreeDecision d_tile_lo = pol.choose(low_p, 16, ch_lo, 16, 6, 16);
    expect(d_tile_lo.use_tree && d_tile_lo.n == 6, "tree_policy: low-prob tile_rem=6 keeps branching 6-node tree");
    expect(Dflash2TreePolicy::draft_budget_for(14, false) == 11 &&
               Dflash2TreePolicy::draft_budget_for(14, true) == 14 &&
               Dflash2TreePolicy::draft_budget_for(2, false) == 2,
           "tree_policy: draft_budget_for buckets automatic tails while honoring explicit caps and sub-4 tails");

    // 4. Flat GB10-like timing (74 ms @ n=8 vs 77 ms @ n=16): even modest tail expands to n=16.
    Dflash2TreePolicy flat;
    flat.begin(512);
    flat.record(16, 77.0, true);
    flat.record(8, 74.0, true);
    float mid_p[16]{1.0f, 0.55f, 0.25f, 0.25f, 0.15f, 0.12f, 0.10f, 0.08f,
                    0.07f, 0.06f, 0.05f, 0.04f, 0.04f, 0.03f, 0.03f, 0.02f};
    const Dflash2TreeDecision d_flat = flat.choose(mid_p, 16, nullptr, 0, 24, 16);
    expect(d_flat.use_tree && d_flat.n == 16, "tree_policy: flat timing ratio chooses wide n=16 on modest tail");

    // 5. Automatic chain & tree picks stay strictly inside {4, 6, 8, 12, 16}, while explicit caps are honored.
    const Dflash2TreeDecision d_auto13 = pol.choose(high_p, 13, high_p, 13, 4, 13, /*explicit_cap=*/false);
    expect(!d_auto13.use_tree && d_auto13.n == 12, "tree_policy: auto chain snaps non-bucket 13 to bucket 12");
    expect(pol.preferred_chain_width(12, false) == 11, "tree_policy: auto fallback snaps max_n=13 to bucket 12");
    const Dflash2TreeDecision d_cap13 = pol.choose(high_p, 13, high_p, 13, 4, 13, /*explicit_cap=*/true);
    expect(!d_cap13.use_tree && d_cap13.n == 13, "tree_policy: explicit cap honors non-bucket chain 13");
    const Dflash2TreeDecision d_cap5 = pol.choose(high_p, 5, nullptr, 0, 24, 5, /*explicit_cap=*/true);
    expect(d_cap5.n == 5 && d_cap5.use_tree, "tree_policy: explicit non-bucket draft-max cap 5 is honored");
    expect(pol.preferred_chain_width(4, true) == 4, "tree_policy: explicit fallback cap 4 is honored");
    for (int trem : {5, 7, 10, 14}) {
        const Dflash2TreeDecision db = pol.choose(high_p, 16, nullptr, 0, trem, 16, false);
        const bool in_bucket = (db.n == 4 || db.n == 6 || db.n == 8 || db.n == 12 || db.n == 16);
        expect(db.use_tree && in_bucket && db.n <= trem, "tree_policy: non-bucket tile_rem stays in strict buckets");
    }

    // 6. Linear best-first tree detection + narrow prose streak + close-context prior inheritance.
    int lin_par[16]{-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
    int lin_dep[16]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    expect(Dflash2TreePolicy::prefix_is_chain(lin_par, lin_dep, 16), "tree_policy: linear prefix detected as chain");
    for (int i = 0; i < 6; ++i) pol.record(8, 28.0, true);
    expect(pol.preferred_chain_width(15) == 7, "tree_policy: narrow prose streak sets tile-fallback chain width to 7");
    pol.begin(600);
    expect(pol.has_time(8) && pol.has_time(16), "tree_policy: nearby context inherits timing priors");
    expect(pol.estimate_ms(8) < pol.estimate_ms(16), "tree_policy: inherited priors preserve ordering");

    // 7. Distant context jump drops stale short-context priors; sustained latency increase converges (no lockout).
    pol.begin(65536);
    expect(!pol.has_time(8) && !pol.has_time(16), "tree_policy: distant context jump does not inherit stale prior");
    pol.record(16, 20.0, true);
    for (int i = 0; i < 20; ++i) pol.record(16, 80.0, true);
    expect(pol.estimate_ms(16) > 65.0, "tree_policy: clamped outliers allow genuine latency jump to converge");

    // 8. Degenerate / NaN inputs stay safe and bounded.
    float bad_p[16];
    for (float & v : bad_p) v = std::numeric_limits<float>::quiet_NaN();
    const Dflash2TreeDecision d_nan = pol.choose(bad_p, 16, bad_p, 16, 16, 16);
    expect(d_nan.n >= 2 && d_nan.n <= 16, "tree_policy: NaN probabilities produce a valid bucket");
    const Dflash2TreeDecision d_zero = pol.choose(nullptr, 1, nullptr, 0, 1, 1);
    expect(d_zero.n == 1 && !d_zero.use_tree, "tree_policy: degenerate n=1 returns {1, false}");
    // 9. Adaptive draft budget narrows 15 -> 7 on steep-timing prose streaks, stays 15 on flat/code/explicit caps,
    // recovers immediately on strong tail probabilities, probes every 24 narrow steps, and resets cleanly in begin().
    {
        Dflash2TreePolicy ab;
        ab.begin(512);
        expect(ab.preferred_draft_budget(15, false) == 15, "tree_policy: draft budget stays 15 before timing probes");
        ab.record(16, 33.8, true);
        ab.record(8, 29.3, true);
        expect(ab.preferred_draft_budget(15, false) == 15, "tree_policy: draft budget stays 15 before low-tail streak");
        for (int i = 0; i < 2; ++i) ab.note_draft_result(15, low_p, 16, 8, 15, false);
        expect(ab.preferred_draft_budget(15, false) == 15, "tree_policy: two narrow steps do not yet enter narrow hold");
        ab.note_draft_result(15, low_p, 16, 8, 15, false);
        expect(ab.preferred_draft_budget(15, false) == 7, "tree_policy: three low-tail narrow steps trim draft budget to 7");
        expect(ab.preferred_draft_budget(15, true) == 15, "tree_policy: explicit cap bypasses narrow hold");
        expect(ab.preferred_draft_budget(5, false) == 5, "tree_policy: small max_drafts bypasses narrow hold");
        // Immediate recovery when the 8th node probability rises (e.g. prose -> code transition).
        ab.note_draft_result(7, high_p, 8, 8, 15, false);
        expect(ab.preferred_draft_budget(15, false) == 15, "tree_policy: strong tail immediately re-opens full draft budget");
        // Re-enter narrow hold and verify periodic safety probe after 24 narrow steps.
        for (int i = 0; i < 3; ++i) ab.note_draft_result(15, low_p, 16, 8, 15, false);
        expect(ab.preferred_draft_budget(15, false) == 7, "tree_policy: re-enters narrow hold after new low-tail streak");
        for (int i = 0; i < 23; ++i) ab.note_draft_result(7, low_p, 8, 8, 15, false);
        expect(ab.preferred_draft_budget(15, false) == 7, "tree_policy: stays narrow before 24th narrow step");
        ab.note_draft_result(7, low_p, 8, 8, 15, false);
        expect(ab.preferred_draft_budget(15, false) == 15, "tree_policy: probes full draft budget after 24 narrow steps");
        // New request resets narrow state cleanly.
        for (int i = 0; i < 3; ++i) ab.note_draft_result(15, low_p, 16, 8, 15, false);
        expect(ab.preferred_draft_budget(15, false) == 7, "tree_policy: narrow hold active before begin()");
        ab.begin(512);
        expect(ab.preferred_draft_budget(15, false) == 15, "tree_policy: begin() clears narrow hold");
        // Flat timing (GB10-like) picks n=16 and never enters narrow hold.
        Dflash2TreePolicy gb10;
        gb10.begin(512);
        gb10.record(16, 77.0, true);
        gb10.record(8, 74.0, true);
        for (int i = 0; i < 10; ++i) {
            const Dflash2TreeDecision dg = gb10.choose(low_p, 16, nullptr, 0, 24, 16);
            gb10.note_draft_result(15, low_p, 16, dg.n, 15, false);
        }
        expect(gb10.preferred_draft_budget(15, false) == 15, "tree_policy: flat timing never narrows draft budget");
    }

    // 10. Regression tests for Issue #300 adaptive draft budget edge cases.
    {
        // (a) Cold-start lo_probe=8 on flat timing must not advance low_wide_streak before has_time(8) exists.
        Dflash2TreePolicy cold;
        cold.begin(512);
        cold.record(16, 77.0, true);
        for (int i = 0; i < 5; ++i) {
            const Dflash2TreeDecision dc = cold.choose(low_p, 16, nullptr, 0, 24, 16);
            expect(dc.n == 8, "tree_policy: cold probe picks lo_probe=8");
            cold.note_draft_result(15, low_p, 16, dc.n, 15, false);
        }
        cold.record(8, 74.0, true);
        cold.record(16, 77.0, true);
        cold.record(8, 29.3, true);
        cold.record(16, 33.8, true);
        cold.note_draft_result(15, low_p, 16, 8, 15, false);
        cold.note_draft_result(15, low_p, 16, 8, 15, false);
        expect(cold.preferred_draft_budget(15, false) == 15,
               "tree_policy: cold-start lo_probe steps do not pre-charge low_wide_streak");
        cold.note_draft_result(15, low_p, 16, 8, 15, false);
        expect(cold.preferred_draft_budget(15, false) == 7,
               "tree_policy: enters narrow hold only after 3 steady-state low-tail steps");

        // (b) Single low-tail wide step right after recovery and right after 24-step probe must not re-enter narrow hold.
        cold.note_draft_result(7, high_p, 8, 8, 15, false);
        expect(cold.preferred_draft_budget(15, false) == 15, "tree_policy: recovery re-opens budget to 15");
        cold.note_draft_result(15, low_p, 16, 8, 15, false);
        expect(cold.preferred_draft_budget(15, false) == 15,
               "tree_policy: single low-tail step after recovery does not snap back to 7");
        cold.note_draft_result(15, low_p, 16, 8, 15, false);
        cold.note_draft_result(15, low_p, 16, 8, 15, false);
        expect(cold.preferred_draft_budget(15, false) == 7, "tree_policy: re-enters narrow hold after 3 fresh steps");
        for (int i = 0; i < 24; ++i) cold.note_draft_result(7, low_p, 8, 8, 15, false);
        expect(cold.preferred_draft_budget(15, false) == 15, "tree_policy: 24-step probe re-opens budget to 15");
        cold.note_draft_result(15, low_p, 16, 8, 15, false);
        expect(cold.preferred_draft_budget(15, false) == 15,
               "tree_policy: single low-tail step after 24-step probe does not snap back to 7");

        // (c) Short tile_rem in [4, 8] with ch_lo on flat timing must not enter narrow hold.
        Dflash2TreePolicy tile;
        tile.begin(512);
        tile.record(16, 77.0, true);
        tile.record(8, 74.0, true);
        for (int trem = 4; trem <= 8; ++trem) {
            const Dflash2TreeDecision dt = tile.choose(low_p, 16, ch_lo, 16, trem, 16);
            expect(dt.n <= 8, "tree_policy: short tile_rem with ch_lo chooses <= 8");
            tile.note_draft_result(15, low_p, 16, dt.n, 15, false, /*eligible_wide=*/trem >= 16);
        }
        expect(tile.preferred_draft_budget(15, false) == 15,
               "tree_policy: short tile_rem <= 8 steps never trigger narrow hold");

        // (d) preferred_chain_width() follows narrow_hold immediately on real note_draft_result() -> record() pairing;
        // strong-tail recovery lifts wide_ema while the 24-step periodic probe does not.
        Dflash2TreePolicy cw;
        cw.begin(512);
        cw.record(16, 33.8, true);
        cw.record(8, 29.3, true);
        expect(cw.preferred_chain_width(15, false) == 15, "tree_policy: chain width starts at 15");
        for (int i = 0; i < 3; ++i) {
            cw.note_draft_result(15, low_p, 16, 8, 15, false, true);
            cw.record(8, 29.3, true);
        }
        expect(cw.preferred_draft_budget(15, false) == 7, "tree_policy: narrow hold entered for chain-width check");
        expect(cw.preferred_chain_width(15, false) == 7,
               "tree_policy: preferred_chain_width drops to 7 immediately on narrow hold");
        const double cw_ms8 = cw.estimate_ms(8);
        for (int i = 0; i < 6; ++i) {
            cw.note_draft_result(7, low_p, 8, 8, 15, false, false);
            cw.record(8, 0.0, false);  // trimmed draft_b=7 step skips timing ms and is not eligible_wide
        }
        expect(cw.estimate_ms(8) == cw_ms8, "tree_policy: trimmed draft_b=7 steps skip req_.time[8] updates");
        cw.note_draft_result(7, high_p, 8, 8, 15, false, false);
        cw.record(8, 0.0, false);
        expect(cw.preferred_draft_budget(15, false) == 15, "tree_policy: draft budget restored to 15 on recovery");
        expect(cw.preferred_chain_width(15, false) == 15,
               "tree_policy: preferred_chain_width restores to 15 immediately on recovery");

        Dflash2TreePolicy cw_probe;
        cw_probe.begin(512);
        cw_probe.record(16, 33.8, true);
        cw_probe.record(8, 29.3, true);
        for (int i = 0; i < 3; ++i) {
            cw_probe.note_draft_result(15, low_p, 16, 8, 15, false, true);
            cw_probe.record(8, 29.3, true);
        }
        expect(cw_probe.preferred_draft_budget(15, false) == 7, "tree_policy: probe check enters narrow hold");
        for (int i = 0; i < 24; ++i) {
            cw_probe.note_draft_result(7, low_p, 8, 8, 15, false, false);
            cw_probe.record(8, 0.0, false);
        }
        expect(cw_probe.preferred_draft_budget(15, false) == 15,
               "tree_policy: 24-step periodic probe re-opens draft budget to 15");
        expect(cw_probe.preferred_chain_width(15, false) == 7,
               "tree_policy: 24-step periodic probe does not lift wide_ema for chain width");

        // (e) Degenerate inputs (tree_n == 1, tree_n == 7, nullptr, NaN) and max_drafts in 11..14.
        Dflash2TreePolicy deg;
        deg.begin(512);
        deg.record(16, 33.8, true);
        deg.record(8, 29.3, true);
        float nan_p[16]{};
        for (float & v : nan_p) v = std::numeric_limits<float>::quiet_NaN();
        for (int i = 0; i < 5; ++i) {
            deg.note_draft_result(15, low_p, 1, 8, 15, false);
            deg.note_draft_result(15, low_p, 7, 8, 15, false);
            deg.note_draft_result(15, nullptr, 16, 8, 15, false);
            deg.note_draft_result(15, nan_p, 16, 8, 15, false);
        }
        expect(deg.preferred_draft_budget(15, false) == 15,
               "tree_policy: degenerate tree_n/nullptr/NaN never enter narrow hold");
        for (int i = 0; i < 3; ++i) deg.note_draft_result(15, low_p, 16, 8, 15, false);
        expect(deg.preferred_draft_budget(15, false) == 7, "tree_policy: enters narrow hold on valid wide inputs");
        for (int md = 11; md <= 14; ++md) {
            expect(deg.preferred_draft_budget(md, false) == 11,
                   "tree_policy: max_drafts in 11..14 stays at bucket budget 11");
        }
        deg.note_draft_result(7, nan_p, 8, 8, 15, false);
        expect(deg.preferred_draft_budget(15, false) == 7, "tree_policy: NaN tail_p does not exit narrow hold");

        // (f) Short tile_rem < 16 with low tail preserves low_wide_streak across tile boundaries (32 -> 32 -> 4 -> 32);
        // high tail at tile_rem < 16 breaks the streak; flat timing at tile_rem = 4 never enters narrow hold.
        Dflash2TreePolicy tb;
        tb.begin(512);
        tb.record(16, 33.8, true);
        tb.record(8, 29.3, true);
        const int trems[4] = {32, 32, 4, 32};
        for (int s = 0; s < 4; ++s) {
            const bool ew = (trems[s] >= 16);
            tb.note_draft_result(15, low_p, 16, ew ? 8 : 4, 15, false, ew);
            if (s < 3) {
                expect(tb.preferred_draft_budget(15, false) == 15,
                       "tree_policy: stays at 15 before 3rd wide-eligible low-tail step");
            } else {
                expect(tb.preferred_draft_budget(15, false) == 7,
                       "tree_policy: enters narrow hold on 4th step across tile_rem=4 boundary");
            }
        }
        Dflash2TreePolicy tb_hi;
        tb_hi.begin(512);
        tb_hi.record(16, 33.8, true);
        tb_hi.record(8, 29.3, true);
        tb_hi.note_draft_result(15, low_p, 16, 8, 15, false, true);
        tb_hi.note_draft_result(15, low_p, 16, 8, 15, false, true);
        tb_hi.note_draft_result(15, high_p, 16, 4, 15, false, false);  // high tail breaks streak
        tb_hi.note_draft_result(15, low_p, 16, 8, 15, false, true);
        expect(tb_hi.preferred_draft_budget(15, false) == 15,
               "tree_policy: high tail at tile_rem < 16 resets low_wide_streak");
        Dflash2TreePolicy tb_wide;
        tb_wide.begin(512);
        tb_wide.record(16, 33.8, true);
        tb_wide.record(8, 29.3, true);
        tb_wide.note_draft_result(15, low_p, 16, 8, 15, false, true);
        tb_wide.note_draft_result(15, low_p, 16, 8, 15, false, true);
        tb_wide.note_draft_result(15, low_p, 16, 16, 15, false, false);  // chosen_n == kMaxN breaks streak despite !eligible_wide
        tb_wide.note_draft_result(15, low_p, 16, 8, 15, false, true);
        expect(tb_wide.preferred_draft_budget(15, false) == 15,
               "tree_policy: chosen_n == kMaxN at tile_rem < 16 resets low_wide_streak even with low tail");
        Dflash2TreePolicy gb10_t4;
        gb10_t4.begin(512);
        gb10_t4.record(16, 77.0, true);
        gb10_t4.record(8, 74.0, true);
        for (int s = 0; s < 6; ++s) {
            const Dflash2TreeDecision dt = gb10_t4.choose(low_p, 16, ch_lo, 16, 4, 16);
            gb10_t4.note_draft_result(15, low_p, 16, dt.n, 15, false, false);
        }
        expect(gb10_t4.preferred_draft_budget(15, false) == 15,
               "tree_policy: flat timing at tile_rem=4 never enters narrow hold");

        // (g) Low-tail chosen_n == 12 enters narrow hold after 3 wide-eligible steps and preserves streak
        // across !eligible_wide boundaries without advancing it; chosen_n == 16 resets streak and exits hold.
        Dflash2TreePolicy n12;
        n12.begin(512);
        n12.record(16, 33.8, true);
        n12.record(8, 29.3, true);
        n12.note_draft_result(15, low_p, 16, 12, 15, false, true);
        n12.note_draft_result(15, low_p, 16, 12, 15, false, true);
        n12.note_draft_result(15, low_p, 16, 12, 15, false, false);  // tile-censored n=12 preserves streak (still 2)
        expect(n12.preferred_draft_budget(15, false) == 15,
               "tree_policy: tile-censored low-tail n=12 does not advance low_wide_streak");
        n12.note_draft_result(15, low_p, 16, 12, 15, false, true);
        expect(n12.preferred_draft_budget(15, false) == 7,
               "tree_policy: three wide-eligible low-tail n=12 steps enter narrow hold");
        n12.note_draft_result(15, low_p, 16, 16, 15, false, true);
        expect(n12.preferred_draft_budget(15, false) == 15,
               "tree_policy: chosen_n == 16 exits narrow hold even with low tail");

        // (h) Separate narrow_time8 tracking never contaminates req_.time[8] or prior_, stays trimmed on steep
        // RTX 3090 latency savings, and disables trimming without 3-step thrashing on flat latency.
        Dflash2TreePolicy nr_steep;
        nr_steep.begin(512);
        nr_steep.record(16, 33.8, true);
        nr_steep.record(12, 31.5, true);
        nr_steep.record(8, 29.3, true);
        for (int i = 0; i < 3; ++i) {
            nr_steep.note_draft_result(15, low_p, 16, 12, 15, false, true);
            nr_steep.record(12, 31.5, true);
        }
        expect(nr_steep.preferred_draft_budget(15, false) == 7,
               "tree_policy: unmeasured narrow_time8 allows first trimmed probe");
        nr_steep.record_narrow(4, 1.0);
        nr_steep.record_narrow(6, 1.0);
        nr_steep.record_narrow(12, 1.0);
        nr_steep.record_narrow(8, 0.0);
        nr_steep.record_narrow(8, std::numeric_limits<double>::quiet_NaN());
        nr_steep.record_narrow(8, 27.5);
        nr_steep.note_draft_result(7, low_p, 8, 8, 15, false, false);
        nr_steep.record(8, 0.0, false);
        expect(nr_steep.estimate_ms(8) == 29.3,
               "tree_policy: record_narrow(8, ms) does not contaminate req_.time[8]");
        expect(nr_steep.preferred_draft_budget(15, false) == 7,
               "tree_policy: steep narrow_time8 saving (27.5 vs 31.5) keeps narrow hold");
        // With only 1 prior sample [27.5], a 500 ms spike pushes the 2-sample median to 263.75 and triggers cooldown.
        nr_steep.record_narrow(8, 500.0);
        nr_steep.note_draft_result(7, low_p, 8, 8, 15, false, false);
        expect(nr_steep.preferred_draft_budget(15, false) == 15,
               "tree_policy: 2-sample Med5 spike exits narrow hold immediately");
        nr_steep.begin(512);
        expect(nr_steep.estimate_ms(8) == 29.3, "tree_policy: begin() keeps pure draft_b=15 prior for n=8");
        for (int i = 0; i < 3; ++i) nr_steep.note_draft_result(15, low_p, 16, 12, 15, false, true);
        expect(nr_steep.preferred_draft_budget(15, false) == 7,
               "tree_policy: begin() clears per-request narrow_time8 without carrying stale lockout");

        Dflash2TreePolicy nr_flat;
        nr_flat.begin(512);
        nr_flat.record(16, 77.0, true);
        nr_flat.record(12, 75.5, true);
        nr_flat.record(8, 74.0, true);
        for (int i = 0; i < 3; ++i) {
            nr_flat.note_draft_result(15, low_p, 16, 12, 15, false, true);
            nr_flat.record(12, 75.5, true);
        }
        expect(nr_flat.preferred_draft_budget(15, false) == 7,
               "tree_policy: flat GPU probes draft_b=7 once before narrow_time8 is measured");
        nr_flat.record_narrow(8, 74.0);
        nr_flat.note_draft_result(7, low_p, 8, 8, 15, false, false);
        nr_flat.record(8, 0.0, false);
        expect(nr_flat.estimate_ms(8) == 74.0, "tree_policy: flat record_narrow does not contaminate req_.time[8]");
        expect(nr_flat.preferred_draft_budget(15, false) == 15,
               "tree_policy: flat narrow_time8 (74.0 vs 75.5) exits narrow hold");
        bool thrashed = false;
        for (int i = 0; i < 12; ++i) {
            nr_flat.note_draft_result(15, low_p, 16, 12, 15, false, true);
            nr_flat.record(12, 75.5, true);
            if (nr_flat.preferred_draft_budget(15, false) != 15) thrashed = true;
        }
        expect(!thrashed, "tree_policy: flat narrow_time8 does not thrash back into narrow hold");

        // Same check without measured time[12] (uses interpolated estimate_ms(12) ~75.97).
        Dflash2TreePolicy nr_flat_est;
        nr_flat_est.begin(512);
        nr_flat_est.record(16, 77.0, true);
        nr_flat_est.record(8, 74.0, true);
        for (int i = 0; i < 3; ++i) nr_flat_est.note_draft_result(15, low_p, 16, 12, 15, false, true);
        nr_flat_est.record_narrow(8, 74.0);
        nr_flat_est.note_draft_result(7, low_p, 8, 8, 15, false, false);
        expect(nr_flat_est.preferred_draft_budget(15, false) == 15,
               "tree_policy: flat narrow_time8 vs interpolated estimate_ms(12) exits narrow hold");
        nr_flat_est.note_draft_result(15, low_p, 16, 12, 15, false, true);
        nr_flat_est.note_draft_result(15, low_p, 16, 12, 15, false, true);
        nr_flat_est.note_draft_result(15, low_p, 16, 12, 15, false, true);
        expect(nr_flat_est.preferred_draft_budget(15, false) == 15,
               "tree_policy: flat interpolated narrow_time8 does not thrash back into narrow hold");

        // Unprofitable narrow_time8 plus strong-tail recovery still lifts wide_ema for preferred_chain_width().
        Dflash2TreePolicy nr_rec;
        nr_rec.begin(512);
        nr_rec.record(16, 77.0, true);
        nr_rec.record(12, 75.5, true);
        nr_rec.record(8, 74.0, true);
        for (int i = 0; i < 3; ++i) {
            nr_rec.note_draft_result(15, low_p, 16, 8, 15, false, true);
            nr_rec.record(8, 74.0, true);
        }
        nr_rec.record_narrow(8, 74.0);
        nr_rec.note_draft_result(7, high_p, 8, 8, 15, false, false);
        expect(nr_rec.preferred_draft_budget(15, false) == 15,
               "tree_policy: unprofitable narrow step with strong tail clears narrow hold");
        expect(nr_rec.preferred_chain_width(15, false) == 15,
               "tree_policy: unprofitable narrow step with strong tail still lifts wide_ema");

        // (i) Med5 resists a single 500 ms OS jitter spike once >= 3 samples exist, and a first-sample spike
        // recovers cleanly after the 64-step wide cooldown (never permanently locking out narrow hold).
        Dflash2TreePolicy nr_med;
        nr_med.begin(512);
        nr_med.record(16, 33.8, true);
        nr_med.record(12, 31.5, true);
        nr_med.record(8, 29.3, true);
        for (int i = 0; i < 3; ++i) nr_med.note_draft_result(15, low_p, 16, 12, 15, false, true);
        expect(nr_med.preferred_draft_budget(15, false) == 7, "tree_policy: med5 enters narrow hold");
        for (int i = 0; i < 3; ++i) {
            nr_med.record_narrow(8, 27.5);
            nr_med.note_draft_result(7, low_p, 8, 8, 15, false, false);
        }
        nr_med.record_narrow(8, 500.0);
        nr_med.note_draft_result(7, low_p, 8, 8, 15, false, false);
        expect(nr_med.preferred_draft_budget(15, false) == 7,
               "tree_policy: single 500 ms spike does not move Med5 median or exit narrow hold");
        nr_med.record_narrow(8, 27.5);
        nr_med.note_draft_result(7, low_p, 8, 8, 15, false, false);
        expect(nr_med.preferred_draft_budget(15, false) == 7,
               "tree_policy: Med5 stays in narrow hold after post-spike sample");

        Dflash2TreePolicy nr_spike1;
        nr_spike1.begin(512);
        nr_spike1.record(16, 33.8, true);
        nr_spike1.record(12, 31.5, true);
        nr_spike1.record(8, 29.3, true);
        for (int i = 0; i < 3; ++i) nr_spike1.note_draft_result(15, low_p, 16, 12, 15, false, true);
        nr_spike1.record_narrow(8, 500.0);
        nr_spike1.note_draft_result(7, low_p, 8, 8, 15, false, false);
        expect(nr_spike1.preferred_draft_budget(15, false) == 15,
               "tree_policy: first-sample 500 ms spike exits narrow hold into cooldown");
        for (int i = 0; i < 64; ++i) {
            nr_spike1.note_draft_result(15, low_p, 16, 12, 15, false, true);
            expect(nr_spike1.preferred_draft_budget(15, false) == 15,
                   "tree_policy: stays at 15 during 64-step wide cooldown");
        }
        for (int i = 0; i < 3; ++i) nr_spike1.note_draft_result(15, low_p, 16, 12, 15, false, true);
        expect(nr_spike1.preferred_draft_budget(15, false) == 7,
               "tree_policy: recovers from first-sample spike after 64-step cooldown + 3 low-tail steps");
        nr_spike1.record_narrow(8, 27.5);
        nr_spike1.note_draft_result(7, low_p, 8, 8, 15, false, false);
        expect(nr_spike1.preferred_draft_budget(15, false) == 7,
               "tree_policy: fresh probe after cooldown clears stale spike and keeps narrow hold");

        // (j) record_narrow() tracks n=4 and n=6 separately without contaminating req_.time[4/6]; flat n=4/6
        // exits narrow hold, and n=8 takes precedence over n=4/6 once measured.
        for (int nb : {4, 6}) {
            Dflash2TreePolicy nr_sub;
            nr_sub.begin(512);
            nr_sub.record(16, 77.0, true);
            nr_sub.record(12, 75.5, true);
            nr_sub.record(8, 74.0, true);
            for (int i = 0; i < 3; ++i) nr_sub.note_draft_result(15, low_p, 16, 12, 15, false, true);
            expect(nr_sub.preferred_draft_budget(15, false) == 7, "tree_policy: enters narrow hold for n=4/6 test");
            nr_sub.record_narrow(nb, 74.0);
            expect(!nr_sub.has_time(nb), "tree_policy: record_narrow(4/6) does not contaminate req_.time[4/6]");
            nr_sub.note_draft_result(7, low_p, 8, nb, 15, false, false);
            expect(nr_sub.preferred_draft_budget(15, false) == 15,
                   "tree_policy: flat n=4/6 trimmed latency exits narrow hold");
        }
        Dflash2TreePolicy nr_prec;
        nr_prec.begin(512);
        nr_prec.record(16, 33.8, true);
        nr_prec.record(12, 31.5, true);
        nr_prec.record(8, 29.3, true);
        for (int i = 0; i < 3; ++i) nr_prec.note_draft_result(15, low_p, 16, 12, 15, false, true);
        nr_prec.record_narrow(4, 26.0);
        nr_prec.record_narrow(6, 27.0);
        nr_prec.note_draft_result(7, low_p, 8, 4, 15, false, false);
        expect(nr_prec.preferred_draft_budget(15, false) == 7,
               "tree_policy: steep n=4/6 trimmed latency stays in narrow hold");
        nr_prec.record_narrow(8, 31.0);
        nr_prec.note_draft_result(7, low_p, 8, 8, 15, false, false);
        expect(nr_prec.preferred_draft_budget(15, false) == 15,
               "tree_policy: narrow_med(8) takes precedence over n=4/6 once measured");

        // (k) When chosen_n == 12 on wide steps with tree_n >= 12, compare actual expected tok/ms
        // exp_acc[8] / narrow_med(8) vs exp_acc[12] / estimate_ms(12).
        float p_mid_hi[16]{1.0f, 0.50f, 0.20f, 0.25f, 0.12f, 0.10f, 0.12f, 0.08f,
                           0.13f, 0.13f, 0.13f, 0.13f, 0.01f, 0.01f, 0.01f, 0.01f};
        float p_mid_lo[16]{1.0f, 0.50f, 0.20f, 0.25f, 0.12f, 0.10f, 0.12f, 0.08f,
                           0.05f, 0.05f, 0.05f, 0.05f, 0.01f, 0.01f, 0.01f, 0.01f};
        Dflash2TreePolicy nr_rate;
        nr_rate.begin(512);
        nr_rate.record(16, 33.8, true);
        nr_rate.record(12, 31.5, true);
        nr_rate.record(8, 29.3, true);
        for (int i = 0; i < 3; ++i) nr_rate.note_draft_result(15, low_p, 16, 12, 15, false, true);
        nr_rate.record_narrow(8, 27.5);
        nr_rate.note_draft_result(7, low_p, 8, 8, 15, false, false);
        expect(nr_rate.preferred_draft_budget(15, false) == 7, "tree_policy: rate test measures narrow_med(8)=27.5");
        // Exit via periodic probe (keeps narrow_med(8)=27.5 and no cooldown).
        for (int i = 0; i < 24; ++i) nr_rate.note_draft_result(7, low_p, 8, 8, 15, false, false);
        expect(nr_rate.preferred_draft_budget(15, false) == 15, "tree_policy: rate test exits via 24-step probe");
        // High tree_prob[8..11]=0.13: 2.89/31.5 (0.09175) > 2.37/27.5 (0.08618) -> refuses trimming.
        for (int i = 0; i < 6; ++i) nr_rate.note_draft_result(15, p_mid_hi, 16, 12, 15, false, true);
        expect(nr_rate.preferred_draft_budget(15, false) == 15,
               "tree_policy: chosen_n=12 with high prob[8..11]=0.13 refuses trimming");
        // Low tree_prob[8..11]=0.05: 2.57/31.5 (0.08159) < 2.37/27.5 (0.08618) -> enters narrow hold immediately (no cooldown).
        for (int i = 0; i < 3; ++i) nr_rate.note_draft_result(15, p_mid_lo, 16, 12, 15, false, true);
        expect(nr_rate.preferred_draft_budget(15, false) == 7,
               "tree_policy: chosen_n=12 with low prob[8..11]=0.05 enters narrow hold");

        // (l) Early returns on tree_n < 8 or non-finite tail_p still clear narrow hold when !narrow_gain_ok().
        for (int mode = 0; mode < 3; ++mode) {
            Dflash2TreePolicy nr_early;
            nr_early.begin(512);
            nr_early.record(16, 77.0, true);
            nr_early.record(12, 75.5, true);
            nr_early.record(8, 74.0, true);
            for (int i = 0; i < 3; ++i) nr_early.note_draft_result(15, low_p, 16, 12, 15, false, true);
            nr_early.record_narrow(8, 74.0);
            if (mode == 0) nr_early.note_draft_result(7, low_p, 4, 4, 15, false, false);
            else if (mode == 1) nr_early.note_draft_result(7, nan_p, 8, 8, 15, false, false);
            else nr_early.note_draft_result(15, low_p, 4, 4, 15, false, false);
            expect(nr_early.preferred_draft_budget(15, false) == 15,
                   "tree_policy: early return on tree_n < 8 or NaN tail_p clears narrow hold when !narrow_gain_ok()");
            // Confirm narrow_hold was actually cleared (not merely masked by narrow_gain_ok()): raise estimate_ms(12)
            // so 74.0 < 0.94 * estimate_ms(12) becomes true again.
            for (int k = 0; k < 10; ++k) nr_early.record(12, 90.0, true);
            expect(nr_early.preferred_draft_budget(15, false) == 15,
                   "tree_policy: early return cleared narrow_hold permanently rather than masking it");
        }
    }
}

int main() {
    test_dflash_tree_policy();
    test_dspine_dense_lattice();
    test_chain_follows_the_unary_argmax();
    test_best_first_builds_the_expected_tree();
    test_best_first_with_one_child_is_the_chain();
    test_ties_break_by_token();
    test_unary_weight_and_edge_move_the_pick();
    test_structure_on_a_random_lattice();
    test_budget_past_the_frontier_stops();
    test_invalid_arguments_are_rejected();
    test_selector_registry();
    if (failures) {
        std::printf("draft_tree: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("draft_tree: ok");
    return 0;
}
