// qwen35_rules.hpp: the batched-verify column budget per device class; the host K/V tail graph kinds; DFlash2 drafter shapes;
// the staged-prompt cache release.
#include "qwen35_rules.hpp"
#include <array>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
int main() {
    using tqllm::qwen35::verify_column_budget;
    using tqllm::qwen35::stage_graph_kind;
    using tqllm::qwen35::dflash2_shape_ok;
    using tqllm::qwen35::dflash_mix_cols;
    using tqllm::qwen35::dflash_attn_rows;
    int fails = 0;
    auto expect = [&](bool ok, const char * what) { if (!ok) { std::printf("FAIL %s\n", what); ++fails; } };
    expect(verify_column_budget(8, false, 64) == 16, "3090 (sm_86): 16 columns");
    expect(verify_column_budget(12, true, 64) == 24, "GB10 (integrated Blackwell): 24 columns (np 8 104.5 -> 135.1 tok/s)");
    expect(verify_column_budget(12, false, 64) == 64, "5060 Ti (discrete Blackwell): the full width");
    expect(verify_column_budget(12, true, 8) == 8 && verify_column_budget(8, false, 8) == 8, "never above the full width");
    // 11-17: a request with nothing in host memory captured placeholder copies; the next request that spilled updated them
    // to the mapped K/V and failed ("generation failed: invalid argument", 27B q8_0 K/V + -fit on, 16 GB)
    expect(stage_graph_kind({0, 0, 0, 0}) != stage_graph_kind({1 << 20, 1 << 20, 0, 0}), "nothing staged vs a host tail: two graphs");
    expect(stage_graph_kind({1 << 20, 0, 0, 0}) != stage_graph_kind({1 << 20, 1 << 20, 0, 0}), "K staged, V not yet: its own graph");
    expect(stage_graph_kind({1 << 20, 1 << 20, 0, 0}) == stage_graph_kind({3 << 20, 2 << 20, 0, 0}), "a growing tail updates in place");
    expect(stage_graph_kind({1 << 20, 1 << 20, 1 << 20, 1 << 20}) == stage_graph_kind({0, 0, 0, 0}), "all compacted: placeholders");
    // 11-17: Qwen3.6-35B-A3B (MoE, 512-wide experts) + its DFlash2 drafter (6144 FFN) was refused as "unsupported DFlash2
    // drafter shape": the check compared the drafter's FFN with the target's, true only for the dense 27B
    expect(dflash2_shape_ok(128, 16, 2, 17408), "27B DFlash2 drafter");
    expect(dflash2_shape_ok(128, 16, 2, 6144), "35B-A3B DFlash2 drafter (FFN 6144 beside 512-wide experts)");
    expect(!dflash2_shape_ok(256, 16, 2, 6144) && !dflash2_shape_ok(128, 8, 2, 6144) && !dflash2_shape_ok(128, 16, 3, 6144) &&
               !dflash2_shape_ok(128, 16, 2, 0), "head_dim / top-k / conv kernel / FFN the kernels do not serve");
    // the drafter's gate|up rows (2 x 6144) are 24x wider than a 512-wide expert's FFN scratch
    expect(dflash_mix_cols(4096 + 2 * 1024, 6144) == 12288, "35B drafter: gate|up wider than q|k|v");
    expect(dflash_mix_cols(4096 + 2 * 1024, 1024) == 6144, "a narrow drafter FFN: q|k|v sets the width");
    expect(dflash_attn_rows(2240, 0, 32768) == 2240 && dflash_attn_rows(0, 0, 32768) == 32768 &&
               dflash_attn_rows(2240, 4096, 32768) == 4096, "attention partials: ring, context, retrieval scratch");
    {   // --split layer forwards (split_step_ops): on every pair of ranks the sends and receives match in order, every rank
        // joins the same broadcasts (block / picks from the last rank, rows, features) in the same order (a mismatch hangs
        // NCCL), and with one sequence only the last rank runs the head; 27B: 64 layers, DFlash2 target layers 1 16 31 46 61
        using tqllm::TrunkOp;
        using tqllm::qwen35::SplitStep;
        using tqllm::qwen35::SplitStepOp;
        using tqllm::qwen35::split_step_ops;
        const std::vector<int> feats = {1, 16, 31, 46, 61};
        const SplitStep steps[] = {SplitStep::chunk, SplitStep::last_chunk, SplitStep::plain, SplitStep::chain,
                                   SplitStep::tree, SplitStep::mtp, SplitStep::to_all};
        auto p2p = [](const SplitStepOp & o) { return o.kind == SplitStepOp::trunk || o.kind == SplitStepOp::late; };
        auto is_send = [&](const SplitStepOp & o) { return p2p(o) && (o.op.kind == TrunkOp::send_rows || o.op.kind == TrunkOp::send_feat); };
        auto is_recv = [&](const SplitStepOp & o) { return p2p(o) && (o.op.kind == TrunkOp::recv_rows || o.op.kind == TrunkOp::recv_feat); };
        auto bcast = [](const SplitStepOp & o) {  // {what, root, feature}; what -1: none
            if (o.kind == SplitStepOp::block) return std::array<int, 3>{0, -2, -1};
            if (o.kind == SplitStepOp::picks) return std::array<int, 3>{1, -2, -1};
            if (o.kind == SplitStepOp::trunk && o.op.kind == TrunkOp::bcast_rows) return std::array<int, 3>{2, o.op.peer, -1};
            if (o.kind == SplitStepOp::trunk && o.op.kind == TrunkOp::bcast_feat) return std::array<int, 3>{3, o.op.peer, o.op.feat};
            return std::array<int, 3>{-1, 0, 0};
        };
        auto pairs_up = [&](const std::vector<tqllm::LayerRange> & rr, SplitStep st, bool head_only, const std::vector<int> & fl) {
            const int w = int(rr.size());
            std::vector<std::vector<SplitStepOp>> ops;
            for (int k = 0; k < w; ++k) ops.push_back(split_step_ops(st, rr, k, head_only, fl));
            for (int a = 0; a < w; ++a) for (int b = 0; b < w; ++b) if (a != b) {
                std::vector<int> sends, recvs;
                for (const auto & o : ops[size_t(a)]) if (is_send(o) && o.op.peer == b) sends.push_back(o.op.feat * 2 + (o.kind == SplitStepOp::late));
                for (const auto & o : ops[size_t(b)]) if (is_recv(o) && o.op.peer == a) recvs.push_back(o.op.feat * 2 + (o.kind == SplitStepOp::late));
                if (sends != recvs) return false;
            }
            std::vector<std::vector<std::array<int, 3>>> bc(static_cast<size_t>(w));
            for (int k = 0; k < w; ++k) for (const auto & o : ops[size_t(k)]) if (bcast(o)[0] >= 0) bc[size_t(k)].push_back(bcast(o));
            for (int k = 1; k < w; ++k) if (bc[size_t(k)] != bc[0]) return false;
            for (int k = 0; k < w; ++k) {  // the block comes before the trunk, the picks after the head, late features last
                int seen_trunk = 0, seen_head = 0, seen_picks = 0, heads = 0;
                for (const auto & o : ops[size_t(k)]) {
                    if (o.kind == SplitStepOp::block && seen_trunk) return false;
                    if (o.kind == SplitStepOp::trunk) seen_trunk = 1;
                    if (o.kind == SplitStepOp::head) seen_head = 1, ++heads;
                    if (o.kind == SplitStepOp::picks && k == w - 1 && !seen_head) return false;
                    if (o.kind == SplitStepOp::picks) seen_picks = 1;
                    if (o.kind == SplitStepOp::late && !seen_picks) return false;
                }
                const bool want_head = st != SplitStep::chunk && (!head_only || st == SplitStep::to_all || w == 1 || k == w - 1);
                if (heads != int(want_head)) return false;
            }
            return true;
        };
        for (int w = 1; w <= 4; ++w) for (bool ho : {false, true}) for (SplitStep st : steps) {
            const auto rr = tqllm::split_ranges(64, w, {});
            expect(pairs_up(rr, st, ho, feats) && pairs_up(rr, st, ho, {}), "split step ops pair up (even split)");
        }
        expect(pairs_up(tqllm::split_ranges(64, 3, {50, 62}), SplitStep::tree, true, feats), "split step ops pair up: features on every rank");
        // one sequence on 2 ranks (31 + 33 layers): no rows go back, rank 0 sends its two target layers (1, 16) to the last
        // rank (a prefill chunk with the forward, a decode step after the picks), the block and the picks come from the last
        // rank; a to_all forward broadcasts the rows and all 5 features
        const auto r2 = tqllm::split_ranges(64, 2, {31});
        auto count = [](const std::vector<SplitStepOp> & v, auto pred) { int c = 0; for (const auto & o : v) c += pred(o); return c; };
        const auto r0 = split_step_ops(SplitStep::tree, r2, 0, true, feats), r1 = split_step_ops(SplitStep::tree, r2, 1, true, feats);
        expect(count(r0, [](const SplitStepOp & o) { return o.kind == SplitStepOp::trunk && o.op.kind == TrunkOp::bcast_rows; }) == 0,
               "head_only: no rows back to rank 0");
        expect(count(r0, [](const SplitStepOp & o) { return o.kind == SplitStepOp::trunk && o.op.kind == TrunkOp::send_feat; }) == 0 &&
                   count(r0, [](const SplitStepOp & o) { return o.kind == SplitStepOp::late && o.op.kind == TrunkOp::send_feat; }) == 2 &&
                   count(r1, [](const SplitStepOp & o) { return o.kind == SplitStepOp::late && o.op.kind == TrunkOp::recv_feat; }) == 2,
               "head_only decode: rank 0's two target layers go to the last rank after the picks");
        const auto c0 = split_step_ops(SplitStep::chunk, r2, 0, true, feats);
        expect(count(c0, [](const SplitStepOp & o) { return o.kind == SplitStepOp::trunk && o.op.kind == TrunkOp::send_feat; }) == 2,
               "head_only prefill chunk: the features with the forward");
        const auto m0 = split_step_ops(SplitStep::mtp, r2, 0, true, feats);
        expect(count(m0, [](const SplitStepOp & o) { return o.op.kind == TrunkOp::send_feat; }) == 0, "head_only MTP step: no features");
        expect(count(r0, [](const SplitStepOp & o) { return o.kind == SplitStepOp::head; }) == 0 &&
                   count(r1, [](const SplitStepOp & o) { return o.kind == SplitStepOp::head; }) == 1, "head_only: the head on the last rank");
        expect(count(r0, [](const SplitStepOp & o) { return o.kind == SplitStepOp::block || o.kind == SplitStepOp::picks; }) == 2,
               "head_only tree step: the block and the picks");
        const auto pl = split_step_ops(SplitStep::plain, r2, 0, true, feats), ch = split_step_ops(SplitStep::chunk, r2, 0, true, feats);
        expect(count(pl, [](const SplitStepOp & o) { return o.kind == SplitStepOp::block; }) == 0 &&
                   count(pl, [](const SplitStepOp & o) { return o.kind == SplitStepOp::picks; }) == 1, "plain step: no block, the picks");
        expect(count(ch, [](const SplitStepOp & o) { return o.kind != SplitStepOp::trunk; }) == 0, "a prefill chunk: the trunk only");
        const auto ta = split_step_ops(SplitStep::to_all, r2, 0, true, feats);
        expect(count(ta, [](const SplitStepOp & o) { return o.kind == SplitStepOp::trunk && (o.op.kind == TrunkOp::bcast_rows || o.op.kind == TrunkOp::bcast_feat); }) == 6 &&
                   count(ta, [](const SplitStepOp & o) { return o.kind == SplitStepOp::head; }) == 1, "to_all: rows and 5 features to every rank, the head everywhere");
        const auto np2 = split_step_ops(SplitStep::tree, r2, 0, false, feats);
        expect(count(np2, [](const SplitStepOp & o) { return o.kind == SplitStepOp::block || o.kind == SplitStepOp::picks; }) == 0 &&
                   count(np2, [](const SplitStepOp & o) { return o.kind == SplitStepOp::head; }) == 1, "--np > 1: every rank on the broadcast rows");
        expect(tqllm::qwen35::split_msg_ints(16) == 49, "message: a 16-column tree's n, tokens, parents, depths");
    }
    // a long prompt's layer stages live in the host-expert cache's VRAM: a decode-path chunk (n <= NVER) after a staged one
    // must find the cache emptied (11-16: the generation-prompt chunk of a staged prompt could hit slots holding stage bytes)
    using tqllm::qwen35::pf_release_before;
    expect(pf_release_before(true, true, 2, 16), "short chunk after staged layers: release the cache first");
    expect(pf_release_before(true, true, 16, 16), "a 16-token chunk takes the decode path too");
    expect(!pf_release_before(true, true, 17, 16), "a grouped chunk keeps staging");
    expect(!pf_release_before(true, false, 1, 16), "nothing staged yet: the cache is intact");
    expect(!pf_release_before(false, false, 1, 16), "no staging (short prompt, decode)");
    // --mtp with host experts: the verify window (5 tokens x 9) must fit the stage / cache window, or every host expert is
    // read in place per assignment and the cache is skipped (29ad98fb: window 2 x 9 = 18 < 45, MTP 23.3 vs 79.8 tok/s)
    using tqllm::qwen35::moe_stage_assignments;
    using tqllm::qwen35::kMtpVerifyTokens;
    expect(moe_stage_assignments(true, 8, true) >= kMtpVerifyTokens * 9, "--mtp: the 5-token verify window is staged");
    expect(moe_stage_assignments(true, 8, true) != 2 * 9, "--mtp: not the two-token decode window of 29ad98fb");
    expect(moe_stage_assignments(false, 8, true) == 18, "no drafter: two tokens x (8 routed + shared)");
    expect(moe_stage_assignments(false, 8, false) == 16, "unfused shared expert: routed only");
    using tqllm::qwen35::mtp_depth_cap;
    expect(mtp_depth_cap(4, 45, 9) == 4, "serve default depth 4 fits the 45-slot window");
    expect(mtp_depth_cap(7, 45, 9) == 4, "--draft-max 7 with host experts: capped to the window (no in-place reads)");
    expect(mtp_depth_cap(7, 0, 9) == 7, "no host experts: no cap");
    expect(mtp_depth_cap(4, 18, 9) == 1, "a two-token window still drafts one");
    expect(mtp_depth_cap(0, 45, 9) == 0 && mtp_depth_cap(0, 18, 9) == 0, "no lookup match stays no draft");
    // CPU decode experts are int8 CPU arithmetic: never under --exact on (default)
    using tqllm::qwen35::moe_cpu_experts_allowed;
    expect(!moe_cpu_experts_allowed(true, 15000, true), "--exact on: no CPU-served experts (pure-GPU bits)");
    expect(moe_cpu_experts_allowed(false, 15000, true), "--exact off with host experts and AVX2: CPU experts");
    expect(!moe_cpu_experts_allowed(false, 0, true), "no host experts: no CPU set");
    expect(!moe_cpu_experts_allowed(false, 15000, false), "no AVX2 / F16C: no CPU set");
    // two cache pools (35B-A3B UD-Q4_K_M: 37 layers Q5_K down, 3 layers Q6_K down), 1536 MiB, --mtp window 45 -> min 90
    // slots: the small pool falls to the stage and its share goes to the large one (before: left unused)
    {
        using tqllm::qwen35::moe_cache_split;
        const long w[2] = {7850, 640};
        const long long b[2] = {1900000, 2000000};
        int s[2] = {-1, -1};
        const double budget = 1536.0 * 1048576.0;
        moe_cache_split(2, w, b, budget, 90, s);
        expect(s[1] == 0, "small pool below two windows: stage");
        expect(s[0] == int(budget / 1900000.0), "large pool takes the whole budget");
        moe_cache_split(2, w, b, budget, 36, s);
        expect(s[0] == int(budget * 7850 / 8490 / 1900000.0) && s[1] == int(budget * 640 / 8490 / 2000000.0),
               "both pools above the minimum: shares by host-expert count");
        moe_cache_split(2, w, b, 1e6, 36, s);
        expect(s[0] == 0 && s[1] == 0, "budget too small for any pool");
    }
    {  // --mtp gate with host experts: every depth timed, the cheapest per token runs, the others are probed
        using namespace tqllm::qwen35;
        // a step of depth d: ms = base + per x d, all drafts accepted (d + 1 tokens); the first step of a depth pays a capture
        auto run = [&](MtpGate & g, int dmax, int room, double base, double per, double capture, int & tokens) {
            const int d = mtp_gate_depth(g, dmax, room);
            const bool first = g.seen[d] == 0;
            mtp_gate_update(g, d, base + per * d + (first ? capture : 0.0), d + 1);
            tokens = d + 1;
            return d;
        };
        MtpGate g;
        int t = 0, d = run(g, 4, 4, 12.0, 9.0, 0.0, t);
        expect(d == 4 && g.n[4] == 0, "gate: deepest first; its first step (graph capture) is not booked");
        for (int i = 0; i < 10; ++i) run(g, 4, 4, 12.0, 9.0, 0.0, t);
        expect(g.n[0] > 0 && g.n[1] > 0 && g.n[2] > 0 && g.n[3] > 0 && g.n[4] > 0, "gate: every depth 0..4 booked");
        expect(mtp_gate_best(g, 4) == 4, "gate: 12 + 9d ms for d + 1 tokens: the deepest is cheapest per token");
        MtpGate h;  // host experts at 10 GB: a deep verify reads the union of its tokens' CPU experts
        for (int i = 0; i < 12; ++i) run(h, 4, 4, 12.0, 13.0, 0.0, t);
        expect(mtp_gate_best(h, 4) == 0, "gate: 12 + 13d ms: plain steps win");
        int probes = 0;
        for (int i = 0; i < 4 * kMtpGateProbe; ++i) probes += run(h, 4, 4, 12.0, 13.0, 0.0, t) != 0;
        expect(probes == 4, "gate: one probe of another depth per kMtpGateProbe steps");
        MtpGate c;  // the room caps the step: the cheapest depth that fits
        for (int i = 0; i < 12; ++i) run(c, 4, 4, 12.0, 9.0, 0.0, t);
        expect(mtp_gate_depth(c, 4, 2) == 2 && mtp_gate_depth(c, 4, 0) == 0, "gate: room 2 -> depth 2, room 0 -> plain");
        expect(mtp_gate_depth(c, 0, 4) == 0, "no drafts asked: none");
        // 007c1346 (fail-first): a capture-heavy first drafted step made plain the best arm; its probe fired at step % 32 == 31
        // and was then capped to res_room - 1 = 0 and booked as plain. Plain steps advance the residency clock one token at a
        // time, so step and clock stay phase-locked and the probe kept landing on room 0: drafting never came back.
        struct OldGate { double ms[2] = {0, 0}; int n[2] = {0, 0}; long step = 0; };
        auto old_depth = [](const OldGate & o, int dmax) {
            if (o.n[1] == 0) return dmax;
            if (o.n[0] == 0) return 0;
            const int best = o.ms[0] <= o.ms[1] ? 0 : 1;
            return (o.step % kMtpGateProbe == kMtpGateProbe - 1 ? 1 - best : best) ? dmax : 0;
        };
        auto old_update = [](OldGate & o, bool dr, double x) { const int a = dr ? 1 : 0; o.ms[a] = o.n[a] ? 0.75 * o.ms[a] + 0.25 * x : x; ++o.n[a], ++o.step; };
        int old_worst = 1 << 30, new_worst = 1 << 30;
        for (int off = 0; off < kResEpoch; ++off) {  // every phase of the clock at the first step
            OldGate o;
            MtpGate n;
            int clock = off, drafted_o = 0;
            for (int toks = 0; toks < 512;) {
                int dd = std::min(old_depth(o, 4), res_room(clock) - 1);
                const double ms = 12.0 + 9.0 * dd + (dd > 0 && o.n[1] == 0 ? 60.0 : 0.0);
                old_update(o, dd > 0, ms / (dd + 1));
                drafted_o += dd > 0, clock += dd + 1, toks += dd + 1;
            }
            clock = off;
            int drafted_n = 0;
            for (int toks = 0; toks < 512;) {
                const int dd = std::min(run(n, 4, res_room(clock) - 1, 12.0, 9.0, 60.0, t), res_room(clock) - 1);
                drafted_n += dd > 0, clock += t, toks += t;
            }
            old_worst = std::min(old_worst, drafted_o), new_worst = std::min(new_worst, drafted_n);
        }
        std::printf("gate under residency rooms, 512 tokens, worst clock phase: old %d drafted steps, new %d\n", old_worst, new_worst);
        expect(old_worst < 30, "reference: the old gate loses drafting at some clock phase (fail-first)");
        expect(new_worst > 100, "gate: drafting comes back whatever the clock phase");
    }
    {  // a layer's expert load from its placement flags (0 VRAM, 1 PCIe set, 2 CPU set); moe_cpu_share:1.0 marks every host
       // expert 2: those layers must stay split (fcfd987a counted the 1s only and loaded them wholly into VRAM: no fit)
        using namespace tqllm::qwen35;
        expect(moe_layer_load(256, 0, 0, false) == MoeLayerLoad::device, "no host experts: VRAM");
        expect(moe_layer_load(44, 212, 0, false) == MoeLayerLoad::split, "PCIe set only: split");
        expect(moe_layer_load(44, 0, 212, false) == MoeLayerLoad::split, "CPU set only (share 1.0): split, not VRAM");
        expect(moe_layer_load(44, 90, 122, false) == MoeLayerLoad::split, "both host sets: split");
        expect(moe_layer_load(0, 256, 0, false) == MoeLayerLoad::host, "every expert on the PCIe path: host");
        expect(moe_layer_load(0, 40, 216, false) == MoeLayerLoad::host, "no VRAM expert left: host (the split needs a VRAM set)");
        expect(moe_layer_load(256, 0, 0, true) == MoeLayerLoad::host, "forced to host");
    }
    {  // adaptive residency: the swap plan, scores, epochs, counted columns
        using namespace tqllm::qwen35;
        const std::vector<int> keys = {0, 1, 2, 3, 4, 5};
        uint32_t sc[6] = {0, 50, 10, 40, 5, 40};
        int slot[6] = {-1, -1, 0, -1, 1, -1};  // keys 2 (10) and 4 (5) mapped in slots 0 and 1, slot 2 free
        auto p = res_plan(keys, sc, slot, {2}, 10);
        expect(p.in == std::vector<std::pair<int, int>>{{1, 2}, {3, 1}, {5, 0}} && p.out == std::vector<int>{4, 2},
               "plan: the best fills the free slot, then winners replace the lowest mapped (ties: lower key)");
        uint32_t sc2[6] = {0, 20, 10, 25, 5, 40};
        p = res_plan(keys, sc2, slot, {}, 10);
        expect(p.in == std::vector<std::pair<int, int>>{{5, 1}} && p.out == std::vector<int>{4},
               "plan: a winner must beat the mapped expert by the margin (25 vs 10 + 16 stays)");
        p = res_plan(keys, sc, slot, {2}, 1);
        expect(p.in.size() == 1 && p.out.empty(), "plan: at most max_swaps copies");
        uint32_t zero[6] = {};
        expect(res_plan(keys, zero, slot, {2}, 10).in.empty(), "plan: an expert never routed is never copied");
        expect(res_score(160, 2, 0) == 160 - (160 >> kResDecayShift) + 2 * kResOne, "score: decay by 1 / 2^kResDecayShift, add the epoch's counts");
        expect(res_score(0, 640, 640) == 640 * kResOne * kResPromptTokens / 640, "score: a long prompt weighs as kResPromptTokens tokens");
        expect(res_score(0, 10, 32) == 10 * kResOne, "score: a short prompt counts in full");
        {  // seed from the profile: a flat layer (256 experts x 100 routings, 8 routed): each expected 0.5 times per 16 tokens
            const uint64_t total = 25600;
            const auto old_seed = [&](uint64_t c) { return res_score(0, c * 8 * kResEpoch / total, 0); };  // daeb17db
            expect(old_seed(100) == 0, "reference: the old seed divides before scaling (0: never copied)");
            expect(res_seed_score(100, total, 8) == kResOne * kResEpoch / 32, "seed: 100 / 25600 x 8 routed x kResEpoch assignments per epoch, in kResOne units");
            expect(res_seed_score(total / 8, total, 8) == old_seed(total / 8), "seed: whole counts as before");
            expect(res_seed_score(1, total, 8) == 0 && res_seed_score(5, 0, 8) == 0, "seed: below 1/16 assignment per epoch, or no profile: 0");
            int seeded_old = 0, seeded_new = 0;  // a 1/r-like layer: how many of 256 experts can be seeded at all
            for (uint64_t e = 1; e <= 256; ++e) {
                const uint64_t c = 100000 / e;
                seeded_old += old_seed(c * total / 100000 / 4) > 0;
                seeded_new += res_seed_score(c * total / 100000 / 4, total, 8) > 0;
            }
            expect(seeded_new > 2 * seeded_old, "seed: a skewed layer seeds far more experts than before");
            std::printf("  seed: %d vs %d (old) of 256 experts with a score\n", seeded_new, seeded_old);
        }
        expect(res_room(0) == kResMapLag && res_room(kResMapLag - 1) == 1 && res_room(kResMapLag) == kResEpoch - kResMapLag &&
               res_room(kResEpoch - 1) == 1 && res_room(kResEpoch) == kResMapLag, "room: up to the next map point or boundary");
        expect(res_events(0, kResMapLag).map && !res_events(0, kResMapLag).boundary && !res_events(1, kResMapLag - 1).map &&
               res_events(kResEpoch - 2, kResEpoch).boundary && !res_events(kResEpoch - 2, kResEpoch).map &&
               res_events(kResEpoch + kResMapLag - 1, kResEpoch + kResMapLag).map && !res_events(kResMapLag, kResMapLag + 3).map,
               "events: map kResMapLag after each boundary, boundary every kResEpoch");
        const uint32_t d[3] = {7, 8, 9}, de[3] = {7, 99, 9};
        expect(res_counted_columns(d, 3, 99, 0, 100) == 4, "counted: pending + every accepted draft");
        expect(res_counted_columns(de, 3, 99, 0, 100) == 2, "counted: nothing after an accepted EOS (plain decoding stops)");
        expect(res_counted_columns(d, 3, 99, 98, 100) == 2, "counted: nothing past the reply length");
        expect(res_counted_columns(d, 0, 99, 0, 100) == 1, "counted: the pending token of a plain step");
        expect(moe_resident_on(true, 1, false) && !moe_resident_on(true, 2, false) && !moe_resident_on(true, 1, true) &&
               !moe_resident_on(false, 1, false), "residency: CPU experts, one slot, not switched off");
        expect(moe_resident_pool_mb(18560, 13934, 870) == (18560 - 13934) * 9 / 10, "pool: 9/10 of the VRAM experts");
        expect(moe_resident_pool_mb(14000, 13934, 870) == 66, "pool: never more than the VRAM experts");
    }
    {  // residency simulations (two layers x 64 experts in one pool of 24 slots, 4 routed per layer and token): a request
       // routes 80 % of its assignments to 6 experts per layer that the profile ranks low
        using namespace tqllm::qwen35;
        const int EL = 64, KL = 4, NK = 2 * EL, S = 24, T = 512;
        auto route = [&](int pos, int l, int k) {  // deterministic per position
            uint32_t h = uint32_t(pos) * 2654435761u ^ uint32_t(l * 97 + k) * 40503u;
            h ^= h >> 13, h *= 0x5bd1e995u, h ^= h >> 15;
            return h % 10 < 8 ? l * EL + 40 + int(h / 10 % 6) : l * EL + int(h / 10 % EL);
        };
        struct Run { std::vector<std::vector<int>> table_at; double cpu = 0; };
        // steps: plain (one column) or MTP-like (random widths and acceptance; capped at the boundaries unless `span`);
        // rejected drafts route garbage and are never counted unless `count_rejected`
        auto run = [&](bool mtp, bool span, bool count_rejected, int max_swaps, bool old_room = false) {
            ResBook b;
            b.init(NK, [&] { std::vector<int> v(NK, 0); return v; }(), {S});
            for (int k = 0; k < NK; ++k) b.score[size_t(k)] = res_score(0, k % EL < 24 ? 8 : 0, 0);  // profile seed: experts 0-23
            b.swap(S), b.map_pending();
            std::mt19937 rng(5);
            std::vector<uint64_t> cnt(NK, 0);
            Run r;
            int dclock = 0, cpu = 0, routed = 0;
            while (dclock < T) {
                int w = 1;
                if (mtp) {
                    w = 1 + int(rng() % 5);
                    if (!span) w = std::min(w, old_room ? kResEpoch - dclock % kResEpoch : res_room(dclock));
                }
                const int acc = mtp ? 1 + int(rng() % w) : 1;
                for (int c = 0; c < w && dclock + c < T + 8; ++c) {
                    if (c < acc) r.table_at.push_back(b.table);
                    for (int l = 0; l < 2; ++l)
                        for (int k = 0; k < KL; ++k) {
                            const int e = c < acc ? route(dclock + c, l, k) : l * EL + int(rng() % EL);
                            if (c < acc && dclock + c >= 128) cpu += b.table[size_t(e)] < 0, ++routed;
                            if (c < acc || count_rejected) ++cnt[size_t(e)];
                        }
                }
                const int before = dclock;
                dclock += acc;
                const ResEvents ev = res_events(before, dclock);
                if (ev.map) b.map_pending();
                if (ev.boundary) {
                    b.map_pending();
                    b.boundary(cnt, 0, max_swaps);
                    std::fill(cnt.begin(), cnt.end(), 0);
                }
            }
            r.cpu = routed ? double(cpu) / routed * KL : 0;
            r.table_at.resize(size_t(T));
            return r;
        };
        const Run plain = run(false, false, false, kResSwapMax), mtp = run(true, false, false, kResSwapMax);
        const Run fixed = run(false, false, false, 0);  // the static set: what 74d749c1 measured (no swaps)
        std::printf("residency sim: host-side (CPU) assignments per layer and token %.2f adaptive vs %.2f static (of %d)\n", plain.cpu,
                    fixed.cpu, KL);
        expect(plain.cpu <= 1.5, "adaptive residency: at most 1.5 of 4 routed per layer to the CPU after warm-up");
        if (fixed.cpu <= 1.5) expect(false, "simulation: the static set must miss (else the test proves nothing)");
        else std::printf("  static set (old code) fails the 1.5 bound: %.2f\n", fixed.cpu);
        expect(plain.table_at == mtp.table_at, "placement per position: MTP verifies (capped at boundaries) == plain steps");
        expect(run(true, true, false, kResSwapMax).table_at != plain.table_at, "control: verifies spanning a boundary diverge");
        expect(run(true, false, false, kResSwapMax, true).table_at != plain.table_at,
               "control: verifies capped at boundaries only (not the map points) diverge");
        bool where = true;  // mapped only at map points, unmapped only at boundaries
        for (size_t p = 1; p < plain.table_at.size(); ++p)
            for (int k = 0; k < NK; ++k) {
                const int a = plain.table_at[p - 1][size_t(k)], c = plain.table_at[p][size_t(k)];
                if (a < 0 && c >= 0 && int(p) % kResEpoch != kResMapLag) where = false;
                if (a >= 0 && c < 0 && int(p) % kResEpoch != 0) where = false;
            }
        expect(where, "placement: copies mapped kResMapLag tokens after the boundary that chose them, losers unmapped at it");
        expect(run(true, false, true, kResSwapMax).table_at != plain.table_at, "control: counting rejected drafts diverges");
    }
    {  // a staged prompt's layer stage with resident experts: stage bytes == the host set's, only non-resident experts from host
        using namespace tqllm::qwen35;
        const int NC = 9, SP = 6, PS = 5;  // cold experts, spans (gate, aux, up, aux, down, aux), pool slots
        const long long per[SP] = {40, 8, 40, 8, 56, 0}, stride[SP] = {40, 8, 40, 8, 56, 0};
        std::vector<std::vector<char>> host(SP), pool(SP), stage(SP);
        const int slot_of[NC] = {-1, 3, -1, -1, 0, 4, -1, -1, 2};  // 4 resident (cold 1, 4, 5, 8), 5 on host
        for (int j = 0; j < SP; ++j) {
            host[size_t(j)].resize(size_t(per[j] * NC));
            for (size_t i = 0; i < host[size_t(j)].size(); ++i) host[size_t(j)][i] = char(i * 7 + size_t(j) * 13 + 1);
            pool[size_t(j)].assign(size_t(stride[j] * PS), char(0x5a));
            for (int c = 0; c < NC; ++c)
                if (slot_of[c] >= 0) std::memcpy(pool[size_t(j)].data() + stride[j] * slot_of[c], host[size_t(j)].data() + per[j] * c, size_t(per[j]));
        }
        auto issue = [&](const int * tab, uint64_t & hb, int & copies) {
            for (int j = 0; j < SP; ++j) stage[size_t(j)].assign(size_t(per[j] * NC), char(0x77));
            char * dst[SP]; const char * hp[SP], * pp[SP];
            for (int j = 0; j < SP; ++j) dst[j] = stage[size_t(j)].data(), hp[j] = host[size_t(j)].data(), pp[j] = pool[size_t(j)].data();
            copies = 0;
            hb = res_stage_issue(res_stage_runs(tab, NC), SP, dst, hp, pp, per, stride, [&](char * d, const char * s, size_t b) {
                std::memcpy(d, s, b), ++copies;
            });
            for (int j = 0; j < SP; ++j) if (stage[size_t(j)] != host[size_t(j)]) return false;
            return true;
        };
        uint64_t hb = 0; int copies = 0;
        const auto runs = res_stage_runs(slot_of, NC);
        expect(runs.size() == 7 && runs[0].slot < 0 && runs[0].n == 1 && runs[2].slot < 0 && runs[2].c0 == 2 && runs[2].n == 2 &&
               runs[5].slot < 0 && runs[5].n == 2, "stage runs: consecutive host experts in one copy, a resident one from its slot");
        expect(issue(slot_of, hb, copies), "stage with resident experts: the stage holds the host set's bytes");
        long long host_per = 0;
        for (long long x : per) host_per += x;
        expect(hb == uint64_t(host_per * 5), "stage: only the 5 non-resident experts are read from host");
        const int none[NC] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};  // daeb17db's stage (every expert from host)
        uint64_t hb_old = 0;
        expect(issue(none, hb_old, copies) && copies == 5, "stage without residents: one host copy per span");
        if (hb_old <= hb) expect(false, "control: the old stage must read more from host");
        else std::printf("  stage: %llu host bytes with residents vs %llu reading every expert from host (old)\n",
                         (unsigned long long)hb, (unsigned long long)hb_old);
        std::vector<char> bad = pool[0];
        pool[0][size_t(stride[0] * 3)] ^= 1;  // a stale slot shows in the stage
        expect(!issue(slot_of, hb, copies), "control: a resident expert is read from its slot (a stale slot is caught)");
        pool[0] = bad;
    }
    {   // the MTP head's VRAM is the same with and without --mtp under adaptive residency (one pool, one placement)
        using tqllm::qwen35::mtp_head_loaded;
        expect(mtp_head_loaded(true, false, false), "--mtp loads the head");
        expect(mtp_head_loaded(false, true, false), "residency without --mtp loads it too (same pool as with --mtp)");
        expect(!mtp_head_loaded(false, true, true), "never beside a DFlash2 drafter");
        expect(!mtp_head_loaded(false, false, false), "no residency, no --mtp: not loaded");
    }
    std::printf("qwen35 rules: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
