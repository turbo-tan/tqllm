#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>
// Pure rules of the qwen35 engine (no CUDA), tested in tests/qwen35_rules.cpp.
#include <array>
#include <cstdint>
#include <vector>

#include "layer_split.hpp"
namespace tqllm::qwen35 {
// Host K/V tail: which of K / V a verify step copies back (stage plan [K bytes, V bytes, K offset, V offset]). With
// nothing to copy the captured node is a 16-byte placeholder between ordinary allocations, and CUDA refuses to update it
// to the mapped K/V (cudaGraphExecMemcpyNodeSetParams1D: invalid argument), so each kind needs its own graph.
inline uint64_t stage_graph_kind(const std::array<int64_t, 4> & s) {
    return uint64_t(s[0] > s[2]) | uint64_t(s[1] > s[3]) << 1;
}
// Columns one batched verify step may hold across slots (drafts per slot shrink as slots grow; the greedy output does not
// depend on the draft length). GA10x GeForce: 16 (3090 c=4: 16 -> 283 / 198, 24 -> 281 / 173, 32 -> 249 / 138 tok/s).
// GB10 (integrated Blackwell): 24 (11-06, TQ4_SX + DFlash2-TQ3, 8 requests total: full width 104.5, 24 -> 135.1, 16 -> 128.0,
// 12 -> 127.0 tok/s; 4 requests 116.7 / 127.9 / 128.9 / 115.6; 1-2 requests unchanged): the verify step grew ~4 ms per column.
// Other Blackwell cards (5060 Ti): the full width, as measured there.
inline int verify_column_budget(int major, bool integrated, int full) {
    if (major < 10) return full < 16 ? full : 16;
    if (integrated) return full < 24 ? full : 24;
    return full;
}
// DFlash2 drafter shapes the draft kernels serve: head_dim 128 (attention_gen128), the top-16 selector lattice and the
// kernel-2 block conv. The FFN width is the drafter's own and is not compared with the target's: the MoE
// Qwen3.6-35B-A3B (512 per expert) pairs with a 6144-wide drafter.
inline bool dflash2_shape_ok(int head_dim, int top_k, int conv_kernel, int ffn) {
    return head_dim == 128 && top_k == 16 && conv_kernel == 2 && ffn > 0;
}
// Columns per row of the drafter's projection scratch: q|k|v, then gate|up of its FFN.
inline uint64_t dflash_mix_cols(int qkv_rows, int ffn) {
    return uint64_t(qkv_rows > 2 * ffn ? qkv_rows : 2 * ffn);
}
// Key rows the drafter's attention scans at most: the K/V ring (or the retrieval scratch beside it), else the context.
inline int dflash_attn_rows(int ring, int retr_rows, int context) {
    if (!ring) return context;
    return ring > retr_rows ? ring : retr_rows;
}
// --split layer: who runs the head, and which of the last rank's decisions travel, for one forward of the qwen35 engine.
// With one sequence (head_only, --np 1) the head, the MTP layer, the DFlash2 drafter and sampling run on the last rank
// only: it sends the block to verify before the forward (block: drafts, tree columns) and the picked tokens after it
// (picks: the first token, the accepted path and the next token), a few ints; the trunk output never travels back. Prefill
// chunks send the DFlash2 feature rows owner -> last rank with the forward; a decode step sends only the accepted rows',
// after the picks (feats_late; MTP steps none). --np > 1 and to_all forwards (Engine::verify, step, drafter_features) keep
// every rank on the broadcast rows and run the head everywhere, as before.
enum class SplitStep {
    chunk,       // a prefill chunk that is not the prompt's last: no head
    last_chunk,  // the prompt's last chunk: the first token
    plain,       // one token, no drafts
    chain,       // a DFlash2 chain
    tree,        // a DFlash2 token tree (and copy / lookup chains)
    mtp,         // MTP drafts
    to_all,      // every rank reads the head output
};
struct HeadPlan {
    bool to_all = true;      // the trunk output and the feature rows go to every rank
    bool head_here = true;   // this rank runs the head (and drafts, samples)
    bool block = false;      // the last rank's block to verify is broadcast before the forward
    bool picks = false;      // the last rank's picked tokens are broadcast after it
    bool feats = true;       // the feature rows travel with the forward
    bool feats_late = false; // the accepted rows' features go owner -> last rank after the picks
};
inline HeadPlan head_plan(SplitStep s, int rank, int world, bool head_only) {
    HeadPlan p;
    if (world < 2 || !head_only || s == SplitStep::to_all) return p;
    p.to_all = false;
    p.head_here = rank == world - 1;
    p.block = s == SplitStep::chain || s == SplitStep::tree || s == SplitStep::mtp;
    p.picks = s != SplitStep::chunk;
    p.feats = s == SplitStep::chunk || s == SplitStep::last_chunk;
    p.feats_late = s == SplitStep::chain || s == SplitStep::tree;
    return p;
}
// One forward's cross-rank operations on `rank`, in order: the block broadcast, the trunk (tqllm::trunk_ops), the head
// (local), the picks broadcast, the accepted rows' features (late). tests/qwen35_rules.cpp: on every pair of ranks the
// sends and receives match, and every rank joins the same broadcasts in the same order.
struct SplitStepOp {
    enum Kind { block, trunk, head, picks, late } kind;
    TrunkOp op{TrunkOp::layers};  // trunk / late: the operation
};
// the feature sends / receives of a head_only forward (owner -> last rank), run after the picks
inline std::vector<TrunkOp> late_feat_ops(const std::vector<LayerRange> & ranges, int rank, const std::vector<int> & feat_layers) {
    std::vector<TrunkOp> out;
    for (const auto & o : trunk_ops(ranges, rank, false, feat_layers))
        if (o.kind == TrunkOp::send_feat || o.kind == TrunkOp::recv_feat) out.push_back(o);
    return out;
}
inline std::vector<SplitStepOp> split_step_ops(SplitStep s, const std::vector<LayerRange> & ranges, int rank, bool head_only,
                                               const std::vector<int> & feat_layers) {
    const int world = int(ranges.size());
    const HeadPlan p = head_plan(s, rank, world, head_only);
    std::vector<SplitStepOp> ops;
    if (p.block) ops.push_back({SplitStepOp::block});
    static const std::vector<int> none;
    if (world > 1)
        for (const auto & o : trunk_ops(ranges, rank, p.to_all, p.to_all || p.feats ? feat_layers : none)) ops.push_back({SplitStepOp::trunk, o});
    if (p.head_here && s != SplitStep::chunk) ops.push_back({SplitStepOp::head});
    if (p.picks) ops.push_back({SplitStepOp::picks});
    if (p.feats_late)
        for (const auto & o : late_feat_ops(ranges, rank, feat_layers)) ops.push_back({SplitStepOp::late, o});
    return ops;
}
// Ints in one block / picks message: a tree's n, tokens, parents and depths (3 x the verify columns), or an accepted path
// of at most `cols` columns plus the next token.
constexpr int split_msg_ints(int cols) { return 1 + 3 * cols; }
// A long prompt borrows the host-expert cache's VRAM as its layer stages (pf_issue) and marks the cache dirty. A chunk
// that takes the decode path (n <= NVER: a short message, the generation prompt) may read that cache (captured verify
// graphs bake the cache path in), so the stages are released before it: the cache tables are emptied (the slots hold stage
// bytes) and the next staged layer's copy waits for that chunk's reads.
inline bool pf_release_before(bool staging, bool dirty, int n, int nver) { return staging && dirty && n <= nver; }
// Host experts in decode: the assignments one step's stage / VRAM cache window holds (tokens x (routed + fused shared)).
// A step wider than the window reads every host expert in place over PCIe, once per assignment, and skips the cache: at
// 29ad98fb the window was 2 tokens, so each --mtp verify of 5 tokens did that (10 GB 35B-A3B: 23.3 tok/s with MTP, 79.8
// without). --mtp: the serve default verify (pending token + 4 drafts).
inline constexpr int kMtpVerifyTokens = 5;
inline int moe_stage_assignments(bool mtp, int routed, bool fused_shared) {
    return (mtp ? kMtpVerifyTokens : 2) * (routed + (fused_shared ? 1 : 0));
}
// MTP drafts per step with host experts: never more than the stage window holds (greedy text does not depend on the draft
// length, so the cap changes speed only). stage_slots 0: no host experts, no cap.
inline int mtp_depth_cap(int depth, int stage_slots, int per_token) {
    if (stage_slots <= 0 || per_token <= 0) return depth;
    const int most = stage_slots / per_token - 1;
    if (depth <= most) return depth;
    return most < 1 ? 1 : most;
}
// How a layer's routed experts load from moe_placement's flags (0 VRAM, 1 host read over PCIe, 2 host computed by the CPU
// threads): every host flag counts (the count of 1s alone put a layer whose host experts are all CPU-served wholly in
// VRAM: TQLLM_DEBUG=moe_cpu_share:1.0 did not fit). No VRAM expert left: the whole layer in host memory on the PCIe path
// (its CPU set is dropped; the split needs a VRAM set).
enum class MoeLayerLoad { device, host, split };
inline MoeLayerLoad moe_layer_load(int vram, int pcie, int cpu, bool force_host) {
    if (force_host || (vram == 0 && pcie + cpu > 0)) return MoeLayerLoad::host;
    return pcie + cpu == 0 ? MoeLayerLoad::device : MoeLayerLoad::split;
}
// The CPU set's share of the host set's profiled routing (TQLLM_DEBUG=moe_cpu_share:R, 0-1). At 1 the CPU threads serve
// every host expert in decode and the VRAM cache only stages long prompts (moe_auto_place stage_layers, alloc_moe_cache).
inline constexpr double kMoeCpuShare = 0.55;
inline double moe_cpu_share(const char * debug_value) { return debug_value ? std::atof(debug_value) : kMoeCpuShare; }
inline bool moe_cpu_serves_all(double share) { return share >= 1.0; }
// CPU-served decode experts compute on the CPU (int8 activations), not the GPU's arithmetic: --exact off only. --exact on
// keeps the pure-GPU bits (FP32 CPU experts were tried: KLD 0.0039 against the GPU engine, not the same bits).
inline bool moe_cpu_experts_allowed(bool exact, long host_mb, bool cpu_isa) { return !exact && host_mb > 0 && cpu_isa; }
// Host-expert cache pools (one per expert byte layout) share one VRAM budget by their host-expert count. A pool needs two
// steps' windows of slots (min_slots); a pool below it uses the stage, and its share goes to the pools that remain.
// slots[i] = 0 for a pool left out.
template <class W, class B>
inline void moe_cache_split(int n, const W & weight, const B & slot_bytes, double budget, int min_slots, int * slots) {
    for (int i = 0; i < n; ++i) slots[i] = weight[i] > 0 && slot_bytes[i] > 0 ? 1 : 0;
    for (bool changed = true; changed;) {
        changed = false;
        double wsum = 0;
        for (int i = 0; i < n; ++i) if (slots[i]) wsum += double(weight[i]);
        for (int i = 0; i < n; ++i) {
            if (!slots[i]) continue;
            const int s = int(budget * double(weight[i]) / wsum / double(slot_bytes[i]));
            if (s < min_slots) { slots[i] = 0, changed = true; break; }
        }
    }
    double wsum = 0;
    for (int i = 0; i < n; ++i) if (slots[i]) wsum += double(weight[i]);
    for (int i = 0; i < n; ++i) slots[i] = slots[i] ? int(budget * double(weight[i]) / wsum / double(slot_bytes[i])) : 0;
}
// --mtp with host experts: each verify reads the union of its tokens' host experts (PCIe or CPU), so a deep draft can lose
// to a shallow one or to plain steps (e99cd056, .77 at 10 GB, exact: verify 81 ms per step for 3.2 tokens vs ~12.5 ms per
// plain token). The gate times every depth 0..dmax (EMA of step ms and of committed tokens per step; the first step of a
// depth is not booked: it captures graphs) and runs the cheapest per token, probing another depth every kMtpGateProbe steps.
// A step may take at most `room` drafts (a verify never spans a residency boundary): a probe the room cannot hold waits for
// a step that can (007c1346 dropped it: plain steps advance the residency clock one token at a time, so the probe step
// kept landing where the room was 0 and was booked as a plain step - 2 to 23 drafted steps per 512-token chat).
// Greedy text does not depend on the draft length: speed only.
inline constexpr int kMtpGateDepths = 8, kMtpGateProbe = 32;
struct MtpGate {
    double ms[kMtpGateDepths] = {}, tok[kMtpGateDepths] = {};  // EMA per depth: step ms, committed tokens per step
    int n[kMtpGateDepths] = {}, seen[kMtpGateDepths] = {};     // booked steps, steps run
    long step = 0;
    int probe = -1, last_probe = 0;                            // depth owed a probe (-1: none)
};
inline int mtp_gate_best(const MtpGate & g, int hi) {  // cheapest booked depth <= hi per token (-1: none booked)
    int best = -1;
    for (int d = 0; d <= hi && d < kMtpGateDepths; ++d)
        if (g.n[d] > 0 && (best < 0 || g.ms[d] * g.tok[best] < g.ms[best] * g.tok[d])) best = d;
    return best;
}
// the drafts of the next step: dmax the most asked, room the most this step may take
inline int mtp_gate_depth(MtpGate & g, int dmax, int room) {
    if (dmax <= 0) return dmax < 0 ? 0 : dmax;
    dmax = dmax < kMtpGateDepths ? dmax : kMtpGateDepths - 1;
    const int cap = room < 0 ? 0 : room < dmax ? room : dmax;
    for (int d = dmax; d >= 0; --d)  // every depth is timed once first (deepest first)
        if (g.n[d] == 0) {
            if (d <= cap) return d;
            if (g.probe < 0) g.probe = d;
        }
    const int best = mtp_gate_best(g, dmax);
    if (g.step % kMtpGateProbe == kMtpGateProbe - 1 && g.probe < 0) {  // round robin over the other depths
        int d = g.last_probe;
        for (int k = 0; k <= dmax; ++k) { d = (d + 1) % (dmax + 1); if (d != best) break; }
        if (d != best) g.probe = g.last_probe = d;
    }
    if (g.probe >= 0 && g.probe <= cap) { const int d = g.probe; g.probe = -1; return d; }
    const int b = mtp_gate_best(g, cap);  // the room cuts the step: the cheapest depth that fits
    return b < 0 ? cap : b;
}
inline void mtp_gate_update(MtpGate & g, int depth, double step_ms, int tokens) {
    ++g.step;
    if (depth < 0 || depth >= kMtpGateDepths || tokens <= 0) return;
    if (g.seen[depth]++ == 0) return;
    const int d = depth;
    g.ms[d] = g.n[d] ? 0.75 * g.ms[d] + 0.25 * step_ms : step_ms;
    g.tok[d] = g.n[d] ? 0.75 * g.tok[d] + 0.25 * double(tokens) : double(tokens);
    ++g.n[d];
}
// ---- adaptive residency of host experts (qwen35moe --exact off, one slot) ----
// A static VRAM set chosen at load from a profile sent 5.4 of 8 routed experts per layer and chat token to the CPU threads
// (11-16, 74d749c1: decode routing across prompts is too flat for any fixed set). Instead most of the VRAM for experts is
// a pool of slots (the host-expert cache's) that follows the routing of the committed text: every host expert is
// computable by the CPU threads, and the GPU computes the ones resident in the pool. Placement must depend on the
// committed text only (CPU int8 and GPU arithmetic differ per expert, so greedy MTP-on == MTP-off needs the same side per
// expert and position):
//  - it changes only at boundaries every kResEpoch committed decode tokens of a request (and at its prompt end) and
//    kResMapLag tokens after each; a verify never spans one (res_room caps the drafts);
//  - kResMapLag tokens after a boundary its copies are mapped (the stream waits for them: never "use if ready");
//    at a boundary the scores (decayed counts of committed positions; rejected drafts and positions past the reply never count)
//    pick the swaps: the losers are unmapped at once, the winners are copied into the freed slots on the copy engine
//    while the next epoch runs (no mapped slot is ever written) and are mapped at the next boundary.
// 11-16 trace of three .188 chats (offline replay, 1948 slots): host-side assignments per layer and token 1.87 at 32
// tokens and halving per boundary, 1.43 at 16 tokens and 1/16 decay per boundary (the static set: 6.60)
// polystrata35g (007c1346's h2h chats trace, ~/work/poly35g/res_sim4.py, MTP steps capped at placement changes, 2490 VRAM
// experts): 8 tokens, 1/8 decay, map lag 2: 2.08 CPU experts per layer and token vs 2.57 at 16 / 1/16 / 4 (lag 16: 2.78);
// modelled chat decode with the depth gate 122 vs 111 tok/s (no MTP 93).
inline constexpr int kResEpoch = 8;               // committed decode tokens between boundaries
inline constexpr int kResDecayShift = 3;          // a boundary keeps score - score / 8
inline constexpr int kResSwapMax = 512;           // expert copies one boundary may start (~1 GB)
inline constexpr uint32_t kResOne = 16;           // score units of one routed assignment
inline constexpr uint32_t kResMargin = kResOne;   // a resident expert is replaced by one routed at least one more time
inline constexpr uint64_t kResPromptTokens = 64;  // a prompt's counts weigh at most as much as 64 decode tokens' counts
// the pool's share of the VRAM experts (the rest: static core). 11-16 trace replay (res_sim2.py, three .188 chats, 2597
// VRAM expert slots): 3/4 1.36, 9/10 1.25 host-side assignments per layer and token
inline constexpr int kResPoolNum = 9, kResPoolDen = 10;
// copies chosen at a boundary are mapped kResMapLag committed tokens later, not at the next boundary (~90 swaps, ~170 MB:
// ~7 ms on PCIe 4.0, under one decode token). Replay: 1.25 -> 1.17 at 9/10.
inline constexpr int kResMapLag = 2;
inline bool moe_resident_on(bool cpu_experts, int nslots, bool debug_off) { return cpu_experts && nslots == 1 && !debug_off; }
// The MTP head in an adaptive-residency run loads with or without --mtp (not beside a DFlash2 drafter): the fit then measures
// the same free memory, sizes the same pool and seeds the same resident experts either way. CPU (int8 activations) and GPU
// expert arithmetic differ, so a pool a few slots smaller (R3 on the V100: 5630 vs 5665) changed the --exact off text with
// --mtp; with one placement, MTP-on text equals MTP-off text.
inline bool mtp_head_loaded(bool want_mtp, bool resident, bool dflash) { return want_mtp || (resident && !dflash); }
// columns the next verify may take: it must end at or before the next placement change (map point or boundary)
inline int res_room(int dclock) {
    const int r = dclock % kResEpoch;
    return r < kResMapLag ? kResMapLag - r : kResEpoch - r;
}
// placement changes crossed by committing positions [before, after): the pending copies mapped (kResMapLag after a
// boundary), a boundary (every kResEpoch)
struct ResEvents { bool map = false, boundary = false; };
inline ResEvents res_events(int before, int after) {
    constexpr int o = kResEpoch - kResMapLag;
    return {(before + o) / kResEpoch != (after + o) / kResEpoch, before / kResEpoch != after / kResEpoch};
}
inline bool res_at_boundary(int dclock) { return dclock > 0 && dclock % kResEpoch == 0; }
// one boundary's score update: decay by 1 / 2^kResDecayShift, add the counts since the last boundary (a prompt's scaled down to kResPromptTokens)
inline uint32_t res_score(uint32_t s, uint64_t count, uint64_t prompt_tokens) {
    uint64_t add = count * kResOne;
    if (prompt_tokens > kResPromptTokens) add = add * kResPromptTokens / prompt_tokens;
    const uint64_t v = uint64_t(s - (s >> kResDecayShift)) + add;
    return v > 0xffffffffull ? 0xffffffffu : uint32_t(v);
}
// A host expert's seed score from the routing profile: its expected routed count per epoch (c / the layer's total x k
// routed x kResEpoch tokens) in kResOne units. daeb17db divided before scaling, so every expert routed less than once per
// epoch seeded 0 and was never copied: 621 of 1948 pool slots seeded at 16-token epochs.
inline uint32_t res_seed_score(uint64_t c, uint64_t layer_total, int k) {
    if (!layer_total) return 0;
    const uint64_t v = c * uint64_t(k) * uint64_t(kResEpoch) * kResOne / layer_total;
    return v > 0xffffffffull ? 0xffffffffu : uint32_t(v);
}
// columns of an MTP verify (pending token + j accepted drafts) that plain decoding would also run: column 0, then each
// accepted draft after which the reply goes on (pushed, not EOS, below `count`). out_size: the reply before this step.
inline int res_counted_columns(const uint32_t * draft, int j, uint32_t eos, size_t out_size, size_t count) {
    int n = 1;
    for (int i = 0; i < j; ++i) {
        if (out_size >= count) break;
        ++out_size;
        if (draft[i] == eos || out_size >= count) break;
        ++n;
    }
    return n;
}
// The swaps of one pool at a boundary. keys: the pool's host experts; score[key]; slot_of[key] the mapped slot or -1;
// free_slots: slots neither mapped nor pending, ascending. Winners (unmapped, score > 0, highest first; ties: lower key)
// first fill free slots, then replace the lowest-scored mapped experts while they beat them by kResMargin. out: keys
// unmapped now; in: (key, slot) copied now and mapped at the next boundary.
struct ResPlan { std::vector<int> out; std::vector<std::pair<int, int>> in; };
inline ResPlan res_plan(const std::vector<int> & keys, const uint32_t * score, const int * slot_of, std::vector<int> free_slots,
                        int max_swaps) {
    ResPlan p;
    std::vector<int> cand, res;
    for (int k : keys) (slot_of[k] < 0 ? cand : res).push_back(k);
    // at most max_swaps of each are taken: order only those (same order as a full sort; 9980 keys: 521 -> 234 us per boundary)
    const size_t mc = std::min(cand.size(), size_t(std::max(0, max_swaps))), mr = std::min(res.size(), size_t(std::max(0, max_swaps)));
    std::partial_sort(cand.begin(), cand.begin() + long(mc), cand.end(), [&](int a, int b) { return score[a] != score[b] ? score[a] > score[b] : a < b; });
    std::partial_sort(res.begin(), res.begin() + long(mr), res.end(), [&](int a, int b) { return score[a] != score[b] ? score[a] < score[b] : a < b; });
    size_t c = 0, r = 0, f = 0;
    while (int(p.in.size()) < max_swaps && c < cand.size() && score[cand[c]] > 0) {
        const int k = cand[c];
        if (f < free_slots.size()) { p.in.push_back({k, free_slots[f++]}); ++c; continue; }
        if (r >= res.size() || uint64_t(score[k]) <= uint64_t(score[res[r]]) + kResMargin) break;
        p.out.push_back(res[r]);
        p.in.push_back({k, slot_of[res[r]]});
        ++r, ++c;
    }
    return p;
}
// The host-side bookkeeping of the pool (pure; the engine adds the copies, the table upload and the stream waits):
// table[key] mapped slot or -1, owner[pool][slot] key mapped or pending there (-1 free), score[key], pending copies.
struct ResBook {
    std::vector<int> table;
    std::vector<std::vector<int>> owner, keys;
    std::vector<uint32_t> score;
    std::vector<std::array<int, 3>> pending;  // (pool, key, slot)
    void init(int nkeys, const std::vector<int> & pool_of_key, const std::vector<int> & slots_of_pool) {
        table.assign(size_t(nkeys), -1), score.assign(size_t(nkeys), 0), pending.clear();
        keys.assign(slots_of_pool.size(), {}), owner.assign(slots_of_pool.size(), {});
        for (size_t p = 0; p < slots_of_pool.size(); ++p) owner[p].assign(size_t(slots_of_pool[p]), -1);
        for (int k = 0; k < nkeys; ++k) keys[size_t(pool_of_key[size_t(k)])].push_back(k);
    }
    void map_pending() {  // the caller made the stream wait for their copies
        for (const auto & pk : pending) table[size_t(pk[1])] = pk[2];
        pending.clear();
    }
    void add(const std::vector<uint64_t> & count) {  // counts without a boundary (the last request's tail): no decay
        for (size_t k = 0; k < score.size(); ++k) {
            const uint64_t v = uint64_t(score[k]) + count[k] * kResOne;
            score[k] = v > 0xffffffffull ? 0xffffffffu : uint32_t(v);
        }
    }
    // a boundary: scores from the counts since the last one (prompt_tokens > 0: a prompt's), then each pool's swaps; the
    // losers are unmapped now, the winners become pending (copy them, then map_pending at the next boundary). Returns
    // the new pending copies.
    std::vector<std::array<int, 3>> boundary(const std::vector<uint64_t> & count, uint64_t prompt_tokens, int max_swaps) {
        for (size_t k = 0; k < score.size(); ++k) score[k] = res_score(score[k], count[k], prompt_tokens);
        return swap(max_swaps);
    }
    std::vector<std::array<int, 3>> swap(int max_swaps) {
        std::vector<std::array<int, 3>> started;
        for (size_t p = 0; p < keys.size() && max_swaps > 0; ++p) {
            if (keys[p].empty()) continue;
            std::vector<int> free_slots;
            for (int i = 0; i < int(owner[p].size()); ++i) if (owner[p][size_t(i)] < 0) free_slots.push_back(i);
            const auto plan = res_plan(keys[p], score.data(), table.data(), std::move(free_slots), max_swaps);
            for (int key : plan.out) table[size_t(key)] = -1;
            for (const auto & [key, slot] : plan.in) owner[p][size_t(slot)] = key, started.push_back({int(p), key, slot});
            max_swaps -= int(plan.in.size());
        }
        pending.insert(pending.end(), started.begin(), started.end());
        return started;
    }
    void unmap_slots(int pool, int from) {  // a staged prompt's stages (pool -1: every pool, every slot); none pending
        for (size_t p = 0; p < owner.size(); ++p)
            for (int s = 0; s < int(owner[p].size()); ++s) {
                const int key = owner[p][size_t(s)];
                if (key < 0 || (pool >= 0 && (int(p) != pool || s < from))) continue;
                table[size_t(key)] = -1, owner[p][size_t(s)] = -1;
            }
    }
};
// A staged prompt's layer stage with adaptive residency (pf_issue): the grouped GEMM reads cold expert c of the layer at
// c x the span's per-expert bytes. A host expert resident in the pool is copied device to device from its slot; only the
// others cross PCIe from the pinned host set, consecutive cold indices in one copy (daeb17db copied every host expert of
// every layer per chunk, resident or not). slot_of_cold[c]: pool slot, or -1. A run: slot -1, n host experts from c0; or
// one expert c0 from pool slot `slot`.
struct ResStageRun { int c0 = 0, n = 0, slot = -1; };
inline std::vector<ResStageRun> res_stage_runs(const int * slot_of_cold, int n_cold) {
    std::vector<ResStageRun> r;
    for (int c = 0; c < n_cold; ++c) {
        const int s = slot_of_cold[c];
        if (s >= 0) r.push_back({c, 1, s});
        else if (!r.empty() && r.back().slot < 0 && r.back().c0 + r.back().n == c) ++r.back().n;
        else r.push_back({c, 1, -1});
    }
    return r;
}
// Issues the runs for `spans` spans: span j's stage at dst[j], host experts at host[j], pool slots at pool[j] (slot s at
// s x stride[j]), per[j] bytes per expert (0: span absent). copy(dst, src, bytes). Returns the bytes read from host.
template <class Copy>
inline uint64_t res_stage_issue(const std::vector<ResStageRun> & runs, int spans, char * const * dst, const char * const * host,
                                const char * const * pool, const long long * per, const long long * stride, Copy && copy) {
    uint64_t from_host = 0;
    for (int j = 0; j < spans; ++j) {
        if (per[j] <= 0) continue;
        for (const auto & u : runs) {
            const size_t b = size_t(per[j]) * size_t(u.n);
            const char * src = u.slot < 0 ? host[j] + size_t(per[j]) * size_t(u.c0) : pool[j] + size_t(stride[j]) * size_t(u.slot);
            copy(dst[j] + size_t(per[j]) * size_t(u.c0), src, b);
            if (u.slot < 0) from_host += b;
        }
    }
    return from_host;
}
// The pool's MiB: kResPoolNum / kResPoolDen of the VRAM left for routed experts (expert_mb - host_mb), at least the two
// long-prompt layer stages it also holds, never more than that VRAM.
inline long moe_resident_pool_mb(long expert_mb, long host_mb, long stage_mb) {
    const long vram = std::max(0L, expert_mb - host_mb);
    return std::min(vram, std::max(stage_mb, vram * kResPoolNum / kResPoolDen));
}
}  // namespace tqllm::qwen35
