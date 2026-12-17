#pragma once
#include <cmath>
// Flash-Next decode decisions that change exactness or memory, as pure functions (no CUDA) so tests/decode_rules.cpp can
// check them on any machine.
#include "image_cache_key.hpp"
#include "gguf.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <vector>
#include <string>
#include "expert_path_rules.hpp"

namespace tqllm::flashnext {

// Decode graphs belong to one DecodeModel (a request's sequence): each model gets a fresh owner id, and its graphs are keyed
// by it and released when the model ends. Keyed by the model's address, a model built where a finished one had lived
// inherited its warm-up calls (its first call captured instead of running plain) and its graph execs, and every finished
// model's execs stayed (G2, the 12 GB np 4 fault hunt).
inline uint64_t next_graph_owner() { static std::atomic<uint64_t> n{0}; return ++n; }
// calls 1-2 of each (owner, layer, rows) run plain, later ones are captured; a plain call (a failed capture) starts over
class GraphWarmup {
    std::map<std::tuple<uint64_t, int, int>, int> calls_;
public:
    bool capture(uint64_t owner, int layer, int n, bool plain, int warmup = 2) {
        int & c = calls_[{owner, layer, n}];
        if (plain) c = 0;
        return ++c > warmup;
    }
    void forget(uint64_t owner) {
        for (auto it = calls_.lower_bound({owner, -(1 << 30), -(1 << 30)}); it != calls_.end() && std::get<0>(it->first) == owner;) it = calls_.erase(it);
    }
    void clear() { calls_.clear(); }
    size_t size() const { return calls_.size(); }
};

// Layer-major prefill without a prepacked pack: the routed experts of a layer go through its bank (prepare loads the
// missing ones) only while they fit in it. Experts read from the GGUF on demand (host_blocks) stream the rest through the
// prefill staging like a pack does: a bank cannot take more experts than its slots (a 28K prompt routes to all 512
// experts of a layer with ~200 slots: "mixed cache: active set exceeds slots"), and a borrowed layer has no bank at all.
// Without either (GB10, every expert resident) the bank holds them all. With a pack only the resident ones use the bank.
inline bool prefill_through_bank(bool prepacked, bool host_blocks, bool bank_ready, int routed, int slots) {
    if (prepacked) return false;
    if (!host_blocks) return true;
    return bank_ready && routed <= slots;
}
// Expert path of one trunk layer call: true = waves (several prepares, grouped per wave), false = one split prepare.
// A prompt chunk (spec off, more than one token) always takes waves. A verify block takes the split path whenever its
// distinct experts fit the layer's slots: the waves path sums the down projection in another order, so choosing it by
// the assignment count made a multi-sequence block (np 4: 4 x 4 rows = 160 assignments) differ from np 1 (F39).
// old_rule = the pre-F39 choice (assignments vs slots), kept for its unit test.
inline bool layer_takes_waves(const std::vector<int> & routed, int n, int topk, int slots, bool spec, bool old_rule = false) {
    if (!(n * topk > slots || (!spec && n > 1))) return false;
    if (!spec || n <= 1 || old_rule) return true;
    std::vector<int> u(routed); std::sort(u.begin(), u.end());
    return std::unique(u.begin(), u.end()) - u.begin() > slots;
}

// Device bytes slots=auto keeps free beside the expert banks. One sequence keeps only the decode reserve and 256 MB of
// working room: a long prompt borrows banks for its attention state and the refill after it stops short of the last
// 512 MB (keeping its full-context state free cost 3090 chats ~16 slots per layer, 85.9 vs 95.7 tok/s at 140 vs 157).
// Several sequences (--np) each keep their own full-context attention / recurrent / MTP state and working room: sized
// for one, np 4 at 32K ran out of memory (F38). The banks are sized while the warm-up model holds a sequence's buffers,
// so that one is in use already: counting it again left 3.35 GB idle at np 2 with both sequences decoding (3090, 11-02:
// 131 slots / layer vs 160 at np 1, 77-79 % hits vs 91 %, aggregate 60-75 vs 80-95 tok/s).
// Mapping page of a VMM K/V buffer of n bytes: 2 MB (the 3090's granule, 2K positions of one layer's K or V), never more
// than the buffer itself rounded to the granule. 32 MB pages (11-03 .. 11-19) mapped every long buffer up to the next 32K
// positions and kept 32-64K positions on the device after a long prompt: 26 x 64 MB = 1664 MB of K/V for a 32K request
// that needs 936 MB, and 1792 MB at 128K for a 32K window (3090, VRAM account 11-19), memory the expert banks refill into.
// (A fixed 32 MB page also mapped 832 MB per short sequence: 3090 np 2, 11-03.)
constexpr size_t kKvPageBytes = size_t(2) << 20;
inline size_t kv_page_bytes(size_t n, size_t granule) {
    if (!granule) return n;
    const size_t page = std::max(granule, kKvPageBytes / granule * granule);
    return std::min(page, (std::max<size_t>(n, 1) + granule - 1) / granule * granule);
}
// Default K/V positions kept on the device when TQFN_KV_HOST_KEEP is unset: 16384 on small-VRAM cards
// (so 32K-64K contexts offload old K/V to host memory and free 600-1800 MiB for expert slots), 32768 otherwise.
constexpr int kKvHostKeepDefault = 32768;
constexpr int kKvHostKeepSmallCard = 16384;
inline int default_kv_host_keep(bool small_card, const char * env = nullptr, size_t kv_pos_bytes = 0) {
    if (env && *env) return std::atoi(env);
    if (small_card) return kKvHostKeepSmallCard;
    if (kv_pos_bytes > 0 && kv_pos_bytes <= 1088) return 2 * kKvHostKeepDefault;
    return kKvHostKeepDefault;
}
// Small-VRAM discrete card (< 16 GiB free or <= 17000 MiB total): applies to both slots=auto and explicit partial
// slots=N manifests so 16 GB cards keep the compact dense cache, staging slices, 64 MTP slots and host-KV defaults.
// Excluded when every expert is explicitly pinned resident (slots >= experts), or on unified / hot-cold paths.
inline bool is_small_card(size_t free_bytes, size_t total_bytes, bool eligible, bool slots_auto, int slots, int experts) {
    if (!eligible) return false;
    if (!slots_auto && experts > 0 && slots >= experts) return false;
    constexpr size_t kSmallFree = size_t(16) << 30;
    constexpr size_t kSmallTotal = size_t(17000) << 20;
    return free_bytes < kSmallFree || (total_bytes > 0 && total_bytes <= kSmallTotal);
}
// The rows kept on the device after a long prompt (kv_to_host): `keep` per card's share of the attention layers. Under
// --split layer a card holds 1 / world of them, so it keeps world x keep positions: 2x RTX 3090, ISTA IQ3_S, moving the
// old rows cost first token and decode alike (64K after 32K: 11.6 s / 156-160 tok/s against 11.2 s / 161 kept; a cold
// 122.7K read 29.5 s / 136 against 28.8 s / 142; same text).
inline size_t kv_host_keep(size_t keep, int world) { return keep * size_t(std::max(1, world)); }
// a buffer moves its old rows only past twice that
inline bool kv_host_moves(size_t len, size_t keep, int world) { return len > 2 * kv_host_keep(keep, world); }
// Device rows a finished (kept) conversation may hold while a new request is short of memory: its older pages go to host
// memory first, before any expert bank gives slots back or the request fails (np 4, 4 x 57K kept, then a 229K prompt: HTTP 500)
inline constexpr size_t kKeptKvKeepRows = 8192;
// Whether a sequence's K/V buffers get VMM pages (the only ones kv_to_host can move). Without mma m16n8 (sm_70) only a
// buffer expected to move gets them (plain buffers stay the Volta default). A kept conversation moves past
// kKeptKvKeepRows too, whatever TQFN_KV_HOST_KEEP says, but only where one can be kept beside another request (np > 1
// with the prompt cache on): with the keep raised to 262144 (slow-PCIe setups) no buffer got VMM pages, so a request or a
// prefill plan short of memory moved 0 bytes of kept conversations and failed (sm_70 x2, np 2, a 66K prompt beside a
// kept 66K one). np 1, or the cache off, keeps plain buffers.
inline bool kv_vmm_pages(bool mma_m16n8, size_t max_rows, size_t keep, int world, bool keeps_others) {
    return mma_m16n8 || kv_host_moves(max_rows, keep, world) || (keeps_others && kv_host_moves(max_rows, kKeptKvKeepRows, world));
}
// Whether every layer this rank runs holds all its experts in the bank (--split layer: the rank's own layers only).
// Then a prefill plan that fits needs no expert staging: staging is allocated only when banks are lent. The general
// plan counted it under --split or a fixed --prefill-borrow (2 x V100-PCIE, every expert resident, a 77.7K chat prompt:
// planned 4085 MB a rank against 3669 MB without staging, which the memory ledger showed was never allocated).
template <class Owns, class Full>
inline bool own_layers_resident(int layers, Owns owns, Full full) {
    int own = 0;
    for (int l = 0; l < layers; ++l) {
        if (!owns(l)) continue;
        ++own;
        if (!full(l)) return false;
    }
    return own > 0;
}
// Whether a prefill lends no expert bank whatever its plan's fit: --prefill-borrow 0, or auto where a small card's
// multi-chunk prompt does not lend every bank (borrow_all). A fixed N > 0 lends N banks even when the plan fits, and
// those layers then allocate staging, so only a plan that lends nothing may drop staging for resident experts.
inline bool plan_lends_no_bank(bool borrow_auto, bool borrow_count, int count, bool small_card, bool multi_chunk) {
    return (borrow_count && count == 0) || (borrow_auto && !(small_card && multi_chunk));
}
// After a long prompt the pages wholly older than the newest `keep` rows go to host memory: [0, kv_host_front) of a buffer
// with rows_per_page rows per page (decode reads them through the gather); the device keeps keep .. keep + one page of rows.
inline size_t kv_host_front(size_t len, size_t keep, size_t rows_per_page) {
    return rows_per_page && len > keep ? (len - keep) / rows_per_page : 0;
}
// Next-layer prediction (expert prefetch) for a decode block: up to predict_n rows per sequence. Counting the rows of the
// whole block switched prefetch off for every batched step (np 2: 2 x 4 rows > 4): 3090 np 2, 11-03, demand misses
// 20-26 -> 75-105 GB per request, prefetch 14-19 -> 0-4.5 GB, aggregate below np 1. Placement only.
// Predicted experts prefetched per token: ranks 1-3 first, then up to rank 6 over stale victims (one sequence, +3.3 % vs
// all ten, 10-11). Several sequences in a step: ranks 1-3 only - the link is busy 67-78 % at np 2-4 and ~12 % of np 4's
// copies were prefetches evicted unused (3090, 11-03).
struct PrefetchRanks { int high, last; };
// (2 best at np >= 4 measured slower: np 4 86 / 82 vs 89 / 84 tok/s, 067fa3d3)
inline PrefetchRanks prefetch_ranks(int sequences) { return sequences > 1 ? PrefetchRanks{3, 3} : PrefetchRanks{3, 6}; }
inline bool predicts(int rows, int predict_n, int sequences) { return rows <= predict_n * std::max(1, sequences); }
// Per-layer slot caps (manifest layer_slots, scaled to the slot total) with every layer at least min_slots, the slots taken
// from the largest layers so the total stays the same. Several sequences need min_slots = sequences x topk: a batched step
// whose rows route more experts than the smallest layer holds steps one slot at a time (batch_drafts -1); 3090 np 10 / 12
// with pinned layer slots (smallest layers under 100): 37-63 % of steps one slot at a time, 52-58 tok/s against 70 at np 8.
// min_slots above the average cannot hold everywhere: then every layer gets the average (the old uniform split).
inline std::vector<int> lift_layer_floor(std::vector<int> caps, int min_slots, int experts) {
    if (caps.empty() || min_slots <= 0) return caps;
    long total = 0; for (int c : caps) total += c;
    const int L = int(caps.size()), avg = int(total / L);
    const int floor = std::min({min_slots, avg, experts});
    long need = 0; for (int & c : caps) if (c < floor) { need += floor - c; c = floor; }
    while (need > 0) {  // one slot at a time from the currently largest layer (ties: lowest index), never below the floor
        int big = -1; for (int l = 0; l < L; ++l) if (caps[size_t(l)] > floor && (big < 0 || caps[size_t(l)] > caps[size_t(big)])) big = l;
        if (big < 0) break;
        --caps[size_t(big)]; --need;
    }
    return caps;
}
// Drafts per slot for one batched verify step of `active` sequences: the most (up to `drafts`) whose rows fit the batch
// (rows <= max_rows; rows x topk routed experts <= the fewest bank slots of any layer unless every expert is resident:
// no layer may take the waves path, or the text differs from np 1). -1: not even one
// token per slot fits, the slots step one at a time. With the full drafts only, np 8 on a 3090 (51 slots / layer)
// stepped one slot at a time for 259 of 260 steps: 27 tok/s together against 84-100 at np 1 (11-03).
// 4+ sequences verify at most 2 drafts each: GB10 np 8, 8 users, 11-11 (one box, both Flash-Next files, texts = np 1):
// 2 drafts 119 / 124-128 tok/s vs 3 drafts 111-114 / 123-127, 4 drafts 85-94 / 111-113; at 4 users 2 and 3 were level
constexpr int kManyDraftCap = 7, kManyActive = 5;
// Rows of one batched decode / verify step, the one limit the drafts rule, the decode arena (fn_engine_load) and the layer
// graphs (layer_graph_rows) share
constexpr int kBatchRowsMax = 512;
inline int batch_drafts(int active, int drafts, int topk, int slots, int experts) {
    const int max_rows = kBatchRowsMax;
    if (active < 2) return drafts;
    if (active >= 33 && slots < experts) drafts = 0;
    else if (active >= kManyActive) drafts = std::min(drafts, kManyDraftCap);
    for (int d = std::max(drafts, 0); d >= 0; --d) {
        const int rows = active * (d + 1);
        if (rows <= max_rows && (slots >= experts || rows * topk <= slots)) return d;
    }
    return -1;
}
// Several sequences step in one shared pass when an MTP or DFlash2 drafter is loaded (or plain decode with drafts == 0).
// A sequence with images (its own M-RoPE table) steps alone.
inline bool batched_spec_step(int active, int drafts, bool images, bool spec_loaded) {
    return active >= 2 && drafts >= 0 && !images && (spec_loaded || drafts == 0);
}
inline int split_batch_drafts(int active, int drafts, int topk, const std::vector<int> & per_rank_fewest, int experts) {
    int fewest = experts;
    for (const int f : per_rank_fewest) fewest = std::min(fewest, f);
    return batch_drafts(active, drafts, topk, fewest, experts);
}
// --split layer: a new request is admitted only when it fits on every rank's card (per_rank_fits[r] = 1 when rank r has
// room); one rank refusing while another admits made them run different requests ("the ranks diverged", 11-30)
inline bool split_admit(const std::vector<int> & per_rank_fits) {
    for (const int f : per_rank_fits) if (!f) return false;
    return true;
}
// One sequence with both drafters: DFlash2's full chain wins code (2x4090 split 11-14: json 224 vs MTP 181 tok/s), MTP
// wins prose (chat 120 vs 112, 112 vs 98). Per request, the drafter with the higher recent tokens per second drafts; the
// other is tried for kPickProbe steps every kPickEvery steps so its rate stays current. Both keep their state fed.
// Measured 11-19 (h2h, tok/s json / python / btree / chat1 / chat2 / 32K), this pick vs forced DFlash2 vs no drafter: one GB10
// 87.7 / 89.1 / 69.4 / 43.5 / 43.5 / 50.5 vs 92.1 / 96.8 / 64.8 / 33.9 / 35.5 / 56.7 vs 85.9 / 84.5 / 72.3 / 46.9 / 45.7 / 47.3;
// one RTX 3090 the pick loses to no drafter everywhere (114 / 103 / 108 / 90 / 86 / 80 vs 120 / 107 / 113 / 96 / 94 / 88). A rule
// on decayed sums with rare probes for a far-behind drafter gained 1-4 % on the 3090 but lost python / 32K on the GB10 (82.7 /
// 48.2): reverted. Open: pick by accept length x each drafter's own step cost (instrumented), not wall time.
struct DrafterPick { double rate[2] = {0, 0}; int seen[2] = {0, 0}; int step = 0, cur = 0; };
constexpr int kPickWarm = 4, kPickEvery = 32, kPickProbe = 2;
constexpr double kPickAlpha = 0.25;
// Both drafters loaded (--drafter auto): each request runs as if only one were: greedy as DFlash2 alone, sampled as MTP
// alone (no DFlash2 capture / inject, MTP side accept on). Sharing steps cost ~10 % either way (3090 16 prompts 12-16:
// shared greedy 278 vs DFlash2 alone 313, shared temp 1.0 218 vs MTP alone 242 tok/s).
inline bool request_uses_dflash(bool dflash_loaded, bool mtp_loaded, float temp) { return dflash_loaded && !(mtp_loaded && temp > 0.f); }
inline bool request_uses_mtp(bool dflash_loaded, bool mtp_loaded, float temp) { return mtp_loaded && !request_uses_dflash(dflash_loaded, mtp_loaded, temp); }
inline int pick_drafter(const DrafterPick & p) {  // 0 = DFlash2, 1 = MTP
    if (p.step < kPickWarm) return 0;
    if (p.step < 2 * kPickWarm) return 1;
    const int best = p.rate[1] > p.rate[0] ? 1 : 0;
    return (p.step % kPickEvery) >= kPickEvery - kPickProbe ? 1 - best : best;
}
inline void drafter_done(DrafterPick & p, int which, int tokens, double seconds) {
    const double r = tokens / std::max(seconds, 1e-6);
    p.rate[which] = p.seen[which]++ ? (1 - kPickAlpha) * p.rate[which] + kPickAlpha * r : r;
    p.cur = which; ++p.step;
}
// The measured state already holds a sequence's working buffers; the 256 MB working room is one shared margin, as at
// np 1: a working room per sequence left 2.9 GB idle at np 8 with all 8 decoding (3090, 11-03: 120 slots / layer).
inline size_t auto_keep_bytes(size_t sequences, size_t state, size_t reserve) {
    return (std::max<size_t>(sequences, 1) - 1) * state + reserve + (size_t(256) << 20);
}
// Extra keep on a small card when DFlash2 is loaded: short prompts (< 256 tokens) skip prefill bank borrowing while
// verify steps still allocate DFlash2 target-layer capture / verify scratch and Volta's 16-row head logits buffer.
constexpr size_t kSmallCardDflashKeepBytes = size_t(352) << 20;
inline size_t small_card_auto_keep_bytes(bool dflash = false) {
    return (size_t(512) << 20) + (dflash ? kSmallCardDflashKeepBytes : 0);
}
// The fewest slots a bank keeps: every distinct expert of the largest verify block (drafts + 1 rows of topk), rounded up
// to 8 (5 drafts x top-10: 64; a small card's 3 drafts: 40), so layer_takes_waves keeps the split path at every bank size.
inline int verify_slot_min(int drafts, int topk) { return ((std::max(drafts, 0) + 1) * topk + 7) / 8 * 8; }
// rows of a decode / verify step whose maps the device can build with every expert resident: the device dedup maps take at
// most 1024 assignments (moe_dedup_maps)
inline int graph_rows_max(int topk) { return 1024 / std::max(topk, 1); }
// rows a decode / verify layer runs as a graph: every row of a batch (kBatchRowsMax, within graph_rows_max; the decode arena
// is sized for as many, so nothing in a captured layer falls back to a pool allocation) with every expert resident (device
// maps), else 8 (the split path waits on the routed ids on the host); more rows run eager
inline int layer_graph_rows(bool full_slots, int topk) { return full_slots ? std::min({kBatchRowsMax, graph_rows_max(topk), 64}) : 8; }
// --np limit: 16 (each layer keeps np x topk slots); 128 when the manifest pins every expert resident (slots >= the expert
// count): no layer runs short of slots, and 128 is the batched kernels' sequence limit
inline int np_max(bool slots_auto, int slots, int experts) { return !slots_auto && slots >= experts ? 128 : 16; }
// The batched attention's split workspace (rows x heads x splits of 128 positions x (dim + 2) floats, fn_dense_attention_
// multi_workspace) stays within the 64 MB the one-sequence path blocks its queries to; above it the sequences take that
// path. Flash-Next's attention layers all carry a QSA indexer, which keeps the batch below 2,048 positions; a file
// without one would reach ~25 MB a row at 128K inside a captured step.
constexpr size_t kAttnWorkspaceMax = size_t(64) << 20;
inline bool attention_multi_fits(int rows, int heads, int dim, int longest) {
    const size_t splits = size_t((std::max(longest, 1) + 127) / 128);
    return size_t(std::max(rows, 0)) * size_t(std::max(heads, 0)) * splits * size_t(dim + 2) * sizeof(float) <= kAttnWorkspaceMax;
}
// A decode / verify call builds its slot and dedup maps on the device (no routed-id readback, the layer's graph runs to
// its end) when its bank holds every expert: rows up to graph_rows_max, whatever the slot count. Bounding the assignments
// by the bank's slots as well stopped a 512-slot top-10 bank at 51 rows (np 18-21 at 3 rows, np 26-32 at 2 ran eager
// with a readback per layer).
inline bool device_maps(int n, int topk, int bank_slots, int experts, bool spec, bool need_dedup = true) {
    return bank_slots >= experts && (spec || n == 1) && (!need_dedup ? n <= kBatchRowsMax : n <= graph_rows_max(topk));
}
// A one-sequence decode / verify layer whose maps are built on the device (every expert resident, no host wait in the layer)
// runs the work that only reads the layer's inputs on a parallel branch (fn_runtime.hpp SideBranch): the shared expert beside
// the router and the routed experts, and in GDN layers the gate / alpha / beta projections beside the qkv projection and the
// conv. Same kernels on the same inputs. Not with several sequences, a prefill sink or --split experts (their own orders).
inline bool side_branches(bool device_maps_on, bool several_seqs, bool prefill_sink, bool expert_exchange) {
    return device_maps_on && !several_seqs && !prefill_sink && !expert_exchange;
}
// The MTP layer's catch-up after each decode step feeds only the next step's drafts: a server that never drafts (drafts=0
// and no DFlash2 drafter) skips it (the plain step then runs the trunk and the head only).
inline bool mtp_after_step(int drafts, bool dflash) { return drafts > 0 || dflash; }
// One verified decode step's tally on a slot (both spec paths): `drafted` drafts were verified and `kept` tokens committed.
template <class Slot> void count_step(Slot & s, size_t drafted, int kept) {
    ++s.steps_; s.toks_ += uint64_t(kept); s.offered_ += drafted; ++s.taken_[size_t(std::min(kept, 16))];
}
// One request's tqserve timings from its slot: steps, drafts offered, drafts accepted, decode us, prefill us. Drafts offered
// are the drafts the steps verified (offered_): the adaptive stop (TQFN_DRAFT_CONF), copy drafts and a DFlash2 block make
// them differ from steps x the most MTP drafts, which overstated draft_n and understated the acceptance rate.
template <class Slot> void reply_timings(uint64_t * st, const Slot & s) {
    st[0] = s.steps_; st[1] = s.offered_; st[2] = s.toks_ - s.steps_; st[3] = s.decode_us_; st[4] = s.prefill_us_;
}
// A trunk call reads the routed ids back for the waves rule (layer_takes_waves) when a block's assignments outnumber the
// bank's slots or a prompt chunk runs; a bank holding every expert never takes waves, so it never reads them.
inline bool reads_routes_for_waves(bool hot_map, bool device_maps_on, int n, int topk, int slots, bool spec) {
    return hot_map || (!device_maps_on && (n * topk > slots || (!spec && n > 1)));
}
// Host state a decode layer step changes before its captured kernels run: the GDN history / state double buffers swap,
// buffers are made on first use (their zero fill is captured too), the attention lengths advance (the QSA keys follow
// them: the next call truncates to len). A captured part that fails has executed nothing, so its plain rerun
// (layer_forward) starts from what this saved; rerunning from the swapped buffers gave silently wrong state.
template<class Ptr> struct StepUndo {
    struct Pair { Ptr * a, * b; const void * a0, * b0; };
    std::vector<Pair> pairs; std::vector<std::pair<Ptr *, bool>> made; std::vector<std::pair<int *, int>> ints;
    void swapped(Ptr & a, Ptr & b) { pairs.push_back({&a, &b, a.get(), b.get()}); }
    void first_use(Ptr & p) { made.push_back({&p, bool(p)}); }
    void value(int & v) { ints.push_back({&v, v}); }
    void restore() {
        for (auto & p : pairs) {
            if (p.a->get() != p.a0 && p.b->get() == p.a0) std::swap(*p.a, *p.b);
            if (!p.b0) p.b->reset();
            if (!p.a0) p.a->reset();
        }
        for (auto & [p, had] : made) if (!had) p->reset();
        for (auto & [p, v] : ints) *p = v;
    }
};

// A layer's slot floor (tier A) from its target: scaled like the slot total (tier_a of tier_b per layer on average), and
// never below min_slots (verify_slot_min, F39), so the text does not depend on how much a long prompt took.
inline int slot_floor(int target, int tier_a, int tier_b, int min_slots = 64) {
    if (tier_b <= 0 || target <= 0) return target;
    return std::min(target, std::max(min_slots, int(int64_t(target) * tier_a / tier_b)));
}

// Slot tiers (a bank sized to what is free, the free memory shared by every layer a refill rebuilds) for one sequence,
// small cards included: without them a 12 GB refill after a 16K prompt rebuilt full banks down to its keep and left 4 of
// 48 layers without one (every expert of those layers a PCIe miss: decode 9.5 tok/s instead of ~48).
inline bool slot_tiers(size_t sequences, bool keep_override) { return sequences == 1 && !keep_override; }

// What regrow() at a request's start keeps free: the base room plus the request's own state, scaled from one sequence's
// full-context state (a long request after a long request keeps the smaller banks instead of rebuilding them unchanged).
inline size_t regrow_keep_bytes(size_t base, size_t state_full, int state_tokens, size_t tokens) {
    if (state_tokens <= 0) return base;
    return base + size_t(double(state_full) * double(std::min(tokens, size_t(state_tokens))) / double(state_tokens));
}

// Per-layer decode graphs (re-captured every step): they remove launch gaps on unified memory (GB10 +5-6 %) and on PCIe
// cards before Blackwell (3090: chat 86.5 vs 83.9 tok/s without), but on a Blackwell PCIe card the re-capture costs more host
// time than it saves (5090 + EPYC 7543: chat 154 without vs 128 with)
inline bool layer_graphs(bool unified_memory, int cc_major) { return unified_memory || cc_major < 12; }
// Fused conv + GDN recurrence kernel: verified on Blackwell sm_120 (RTX 5060 Ti) and sm_121 (GB10); keep off on older archs.
inline bool gdn_fused_arch_ok(int cc_major, int cc_minor) { return cc_major == 12 && (cc_minor == 0 || cc_minor == 1); }

// Between requests the engine-wide prefill buffers (staging halves, dense fp16 pool, QSA / GDN scratch) and the larger
// prefill arena are handed back so a discrete card's expert banks can use the memory. On unified memory
// (GB10: every expert resident, ~25 GB free in prefill) they stay: freeing and re-allocating them cost each request
// ~0.1-0.3 s (the 3.4K request's arena resize alone 0.12 s). Only while 20 GB stay free (the GB10 margin: a .44 brain at
// np 4 x 131K had 16.3 GB free with them kept after a 24K prompt; below the margin they are handed back as on a 3090).
inline bool keep_prefill_buffers(bool unified_memory, size_t free_bytes) { return unified_memory && free_bytes >= (size_t(20) << 30); }
// the dense FP16 weight pool's size for a block of `tokens` rows: the configured pool from --dense-min tokens, 0 below it
// (the copy then lives in the call's scratch)
inline size_t dense_pool_for(size_t pool_bytes, int dense_min, int tokens) { return dense_min > 0 && tokens >= dense_min ? pool_bytes : 0; }
// a bounded prompt's dense fp16 pool: the largest layer's copies seen so far plus a quarter and 32 MB, at most the cap
// (the cap until a layer was seen). Qwen4-35B-A3B uses 88 MB a layer of the 600 MB cap; long prompts keep the cap
// (sized pools there read the 105K row 0.26 s slower).
inline size_t dense_pool_size(size_t cap, size_t seen) {
    if (!seen) return cap;
    return std::min(cap, (seen + seen / 4 + (size_t(32) << 20) + 255) / 256 * 256);
}
// Partial-resident or low-free-VRAM cards run up to 2560 rows in per-call scratch (one_pass) so a ~2.3K prompt does not
// allocate a 160-600 MB dense fp16 pool for a few hundred tail rows past sub=2048.
inline int prefill_one_pass_max(int sub, bool all_experts_resident, size_t free_bytes) {
    return (!all_experts_resident || free_bytes < (size_t(1536) << 20)) ? std::max(sub, 2560) : sub;
}
inline size_t select_prefill_reserve_bytes(bool reserve_set, long reserve_mb, bool qsa_active, bool mma_m16n8 = true) {
    if (reserve_set) return size_t(std::max(0L, reserve_mb)) << 20;
    if (!mma_m16n8) return size_t(qsa_active ? 512 : 320) << 20;
    return size_t(qsa_active ? 384 : 256) << 20;
}
// The kernel workspace the general prefill plan (--split, or a fixed --prefill-borrow) counts when it admits a prompt on
// a small card without mma m16n8: the planned figure with the chunk choice's workspace (chunk_ws, 1024 MB with QSA)
// swapped for the sized plan's (sized_ws, 512 MB); any margin on top (>128K prompts) stays. 2 x Tesla V100 16 GB,
// --split layer, every expert resident: a 77.8K / 128.1K chat prompt planned 3669 / 4321 MB and used 2027 / 2437 MB of
// the free memory at its lowest. Only the admit need changes: the chunk and grid choice, the banks lent and the
// catch-up peak keep the planned figure. Callers pass chunk_ws == sized_ws where the rule does not apply.
inline size_t admit_workspace(size_t planned, size_t chunk_ws, size_t sized_ws) {
    return chunk_ws > sized_ws && planned >= chunk_ws ? planned - (chunk_ws - sized_ws) : planned;
}

// Startup expert bank preload: full banks (GB10 512/512, 3090 256/256) always preload every expert; partial-resident
// discrete cards with a host RAM pack (16 GB V100 / 5060 Ti: 183/256 slots) preload min(bank_slots, experts) slots at
// start-up too so the first prompt hits 71 % of experts in VRAM instead of streaming into 11.9 GB of empty slots (1.53 s
// cold ctx2k -> ~0.8 s). Host-tier GGUF-on-demand runs (preload_partial = false) keep first-use fill to avoid SSD reads.
inline int startup_preload_count(int bank_slots, int experts, bool preload_partial = false) {
    if (experts <= 0 || bank_slots <= 0) return 0;
    if (bank_slots >= experts) return experts;
    return preload_partial ? bank_slots : 0;
}
inline bool preload_all_experts(int bank_slots, int experts) {
    return experts > 0 && startup_preload_count(bank_slots, experts, false) == experts;
}

// Unified bank refill policy (selected by hardware/topology dispatcher, executed by one refill path):
// - unified memory or full-resident single card: reload all held experts so full-bank device maps / CUDA graphs stay active;
// - --split layer: 1 expert now, remaining held experts queued for inter-rank step drip (kDripBytes);
// - partial-resident single discrete card (16 GB V100 / 5060 Ti, or 24 GB on >24 GB MoE): load the prompt-tail hot
//   experts now (16..24 per bank on sm_80+, 10..14 on sm_70) and drip the remaining held experts per slot beside decode
//   steps (32 / 48 MB per step, only after a step with at most 2 / 4 demand misses), the rest when the request ends.
struct RefillLoad { size_t now = 0, later = 0; };
struct RefillPolicy {
    size_t eager_min = 1;
    size_t eager_max = 1;
    size_t queue_max = 0;
    size_t step_drip_bytes = 0;
    uint64_t max_prev_misses = UINT64_MAX;
    bool slot_waits = false;
    bool drain_on_done = false;
};
// a decode / verify forward of at most this many rows drips refill experts, at most kDripBytes per forward under --split
constexpr int kDripRows = 64;
constexpr size_t kDripBytes = size_t(192) << 20;

inline RefillPolicy select_refill_policy(bool split, bool unified, bool full_model_resident, bool mma_m16n8 = true,
                                         int bank_slots = 0, bool small_card = false) {
    if (unified) return {SIZE_MAX, SIZE_MAX, 0, 0, UINT64_MAX, false, false};
    if (split) return {1, 1, SIZE_MAX, kDripBytes, UINT64_MAX, false, false};
    if (full_model_resident || !mma_m16n8) return {SIZE_MAX, SIZE_MAX, 0, 0, UINT64_MAX, true, false};
    const size_t eager_hi = (!small_card && bank_slots >= 200)
        ? std::max<size_t>(24, size_t(bank_slots) / 4)
        : 24;
    return {16, eager_hi, SIZE_MAX, size_t(32) << 20, 2, true, true};
}
inline RefillLoad plan_refill(size_t held, size_t tail_count, const RefillPolicy & p) {
    if (held == 0) return {0, 0};
    if (p.eager_min == SIZE_MAX || p.eager_max == SIZE_MAX) return {held, 0};
    const size_t lo = std::min(held, p.eager_min);
    const size_t hi = std::min(held, std::max(p.eager_min, p.eager_max));
    const size_t now = std::clamp(tail_count, lo, hi);
    const size_t rem = held - now;
    const size_t later = p.queue_max == SIZE_MAX ? rem : std::min(rem, p.queue_max);
    return {now, later};
}
inline bool allow_idle_prefill(size_t free_bytes, size_t min_headroom_bytes = size_t(256) << 20) {
    return free_bytes >= min_headroom_bytes;
}
inline size_t bank_tier_keep_bytes(bool small_card, bool single_slot_full) {
    if (!small_card) return size_t(256) << 20;
    return single_slot_full ? (size_t(256) << 20) : (size_t(512) << 20);
}
// regrow() / grow_into() already verify post-swap fr >= keep_free + grow (and shrink_to_free() increases free VRAM),
// so rebuild_in_place() only needs transient headroom while old and new banks briefly coexist during the D2D copy.
inline size_t in_place_rebuild_headroom(size_t caller_keep, size_t max_transient = size_t(64) << 20) {
    return std::min(caller_keep, max_transient);
}
// Greedy water-fill slot choice for one pending bank during refill:
// Keep as many full_bank layers at target_slots as possible when the remaining pending layers still fit
// at max(floor, target / 2); otherwise share free memory evenly across the remaining pending layers.
inline int choose_tier_cap_slots(size_t free_bytes, size_t margin_bytes, size_t per_slot_bytes,
                                 size_t share_bytes, size_t rem_half_floor_bytes,
                                 int floor_slots, int target_slots) {
    if (!per_slot_bytes) return target_slots;
    const size_t avail = free_bytes > margin_bytes ? free_bytes - margin_bytes : 0;
    if (avail >= size_t(target_slots) * per_slot_bytes + rem_half_floor_bytes) return target_slots;
    const size_t fit = share_bytes ? avail / share_bytes : 0;
    return int(std::clamp<size_t>(fit, size_t(floor_slots), size_t(target_slots)));
}
// --split layer (head_only), a multi-chunk prompt: the last rank sends the first token once every rank's post-prompt
// work is done (MTP layer, K/V move, refill), so none of it lands in the first decode steps (sent at the pick, rank 0
// published it and its first step then waited for the last rank's refill: 2x 3090, 64K after 32K, ~0.13 s). A rank
// that finished its layers before the last one drains its refill queue meanwhile (its link is idle there: rank 0
// waited 1.6 s at 64K) instead of dripping it into decode.
inline bool split_first_token_late(bool head_only, bool multi_chunk) { return head_only && multi_chunk; }
inline bool split_drain_refill(bool head_only, bool multi_chunk, bool head) { return split_first_token_late(head_only, multi_chunk) && !head; }

// --split layer, one sequence: the prompt's chunk (no --prefill-chunk given). The ranks pipeline the chunks, so the first
// token waits for about b * T * (1 + 1 / C) + a * (C + 1): one chunk of the other rank on top of a rank's whole share, and
// a fixed cost per chunk (a ~ 0.3 s: every lent layer streams its experts again; b ~ 0.15 ms per row on a 3090 rank).
// C = sqrt(b * T / a) chunks: 2x 3090, 32K 4 x 8K (the 16K chunks left the last rank idle for the first one's 2.9 s),
// 120K 8 x 15K, at most the engine chunk, at least 4K.
inline int split_prefill_chunk(int new_tokens, int chunk) {
    if (new_tokens <= 0 || chunk <= 0) return chunk;
    const int c = std::max(1, int(std::lround(std::sqrt(double(new_tokens) / 2000.0))));
    const int size = ((new_tokens + c - 1) / c + 1023) / 1024 * 1024;
    return std::max(std::min(chunk, 4096), std::min(chunk, size));
}
template<class Peer>
inline Peer * split_prefill_setup_peer(Peer * split, size_t slots) {
    return split && split->world() == 2 && slots == 1 ? split : nullptr;
}

// A local allocation or validation failure must reach both ranks before they transfer rows or start the forward.
template<class Peer>
inline void agree_split_prefill_phase(Peer * split, std::exception_ptr error, bool & agreed_failure,
                                     uint64_t transfer_bytes = 0) {
    if (split) {
        constexpr uint64_t failed = std::numeric_limits<uint64_t>::max();
        const uint64_t mine = error ? failed : transfer_bytes;
        uint64_t ranks[2] = {};
        try { split->ctl_all_gather(&mine, ranks, sizeof mine); }
        catch (...) { split->shutdown(); throw; }
        agreed_failure = ranks[0] == failed || ranks[1] == failed || ranks[0] != ranks[1];
        if (!error) {
            if (ranks[0] == failed || ranks[1] == failed) throw std::runtime_error("prefill setup failed on the other layer rank");
            if (ranks[0] != ranks[1]) throw std::runtime_error("the layer ranks disagree on the image embedding transfer");
        }
    }
    if (error) std::rethrow_exception(error);
}

// --split layer beside the two-rank one-sequence path (more ranks, or --np > 1): the bank borrow and the K/V / arena
// set-up check each card's own free memory. One rank refusing a prompt the others ran left the ranks on different sets
// of requests ("the ranks diverged (forward of 262144 bytes here, 196608 on rank 2)", 4 ranks, np 2, mixed V100 / CMP
// cards, #203). Every rank runs the phase, then one vote (min_all: the minimum over all ranks, a collective every rank
// reaches): a rank that failed rethrows its own error, the others refuse with an out-of-memory error, so tqserve queues
// the request on rank 0 (admission.hpp) whichever rank was short, and no rank runs a forward for it.
inline constexpr const char * kSplitPeerRefused =
    "out of memory: another --split layer rank cannot fit this prompt's prefill; every rank refuses it";
template<class MinAll, class Phase>
inline void agree_split_setup(const MinAll & min_all, const Phase & phase) {
    std::exception_ptr error;
    try { phase(); }
    catch (...) { error = std::current_exception(); }
    int ok = error ? 0 : 1;
    min_all(ok);
    if (error) std::rethrow_exception(error);
    if (!ok) throw std::runtime_error(kSplitPeerRefused);
}

// Only rank-local work belongs in the callback: the failure vote must be its next collective on both ranks.
template<class Peer, class Phase>
inline void prepare_split_prefill_phase(Peer * split, bool & agreed_failure, const Phase & phase) {
    if (!split) { phase(); return; }
    std::exception_ptr error;
    try { phase(); }
    catch (...) { error = std::current_exception(); }
    agree_split_prefill_phase(split, error, agreed_failure);
}

inline bool valid_split_prefill_schedule(int chunk, int block, int grid, bool turn) {
    return chunk > 0 && block > 0 && (!turn || grid > 0);
}
struct SplitPrefillSchedule { int chunk, block, grid, planned, explicit_chunk; };
inline SplitPrefillSchedule agree_split_prefill_schedule(SplitPrefillSchedule first, SplitPrefillSchedule second,
                                                        bool turn) {
    if (first.planned != second.planned) throw std::runtime_error("--split layer: ranks disagree on prefill planning");
    const auto valid = [turn](const SplitPrefillSchedule & s) {
        return s.planned ? valid_split_prefill_schedule(s.chunk, s.block, s.grid, turn)
                         : s.chunk > 0 && s.block == 0 && s.grid == 0;
    };
    if (!valid(first) || !valid(second)) throw std::runtime_error("--split layer: invalid prefill schedule");
    if (!first.planned || (turn && (first.explicit_chunk || second.explicit_chunk))) {
        first.chunk = std::min(first.chunk, second.chunk);
        first.block = std::min(first.block, second.block);
        first.grid = std::min(first.grid, second.grid);
    }
    return first;
}
// --exact off: a prefill block's dense FP16 GEMMs accumulate in fp16. GeForce Ampere runs fp32-accumulate HMMA at half
// rate (3090, cuBLAS 4096 x 8192 x 2048: 2.24 ms fp32 accumulate, 1.15 ms fp16); the dense GEMMs were 2.4 of the 5.9 s a
// split rank computes for a 32K prompt. Decode / verify blocks and --exact on keep fp32 accumulate (the exact text).
constexpr int kFastAccRows = 256;
inline bool fast_accumulate(bool exact, int rows) { return !exact && rows >= kFastAccRows; }
// QSA raw indexer keys: a ring of the newest cells plus a pinned host mirror on discrete GPUs (~0.9 GB of VRAM back at
// 128K); on unified memory (GB10) pinned host memory is the same memory, so the full array stays (no mirror, no D2H per
// append). Returns the ring's cells (0: the default ring).
inline int qsa_key_ring_cells(bool unified_memory, int max_cells) { return unified_memory ? max_cells : 0; }

// --prompt-cache: prompt tokens a slot reuses. Its last prompt `seq` left its state at `snap` (kTail before that prompt's
// end); a new prompt reuses [0, snap) when it is longer than snap and equals seq on [0, snap] (the token at snap pairs with
// residual snap - 1 in the MTP KV). Anything else prefills from 0.
template<class A, class B> inline int reusable_prefix(const A & seq, int snap, const B & prompt) {
    if (snap <= 0 || prompt.size() <= size_t(snap) || seq.size() <= size_t(snap)) return 0;
    for (size_t i = 0; i <= size_t(snap); ++i) if (int64_t(seq[i]) != int64_t(prompt[i])) return 0;
    return snap;
}
inline bool image_snapshot_matches(const std::vector<tqllm::ImageSpanKey> & prev,
                                   const std::vector<tqllm::ImageSpanKey> & cur, uint32_t snap) {
    // The row at snap - 1 may pair with the first image embedding even though no image row is in [0, snap).
    auto starts_at_snap = [snap](const auto & images) {
        return std::any_of(images.begin(), images.end(), [snap](const auto & im) { return im.at == snap; });
    };
    return tqllm::image_prefix_limit(prev, cur, snap) == snap && !starts_at_snap(prev) && !starts_at_snap(cur);
}
struct SplitKeptPrefix {
    int rows = 0, live = 0, step_rows = 0, cache_mode = 0;
    int verify = 0;
};
inline bool split_kept_matches(const SplitKeptPrefix & first, const SplitKeptPrefix & second) {
    return first.rows == second.rows &&
           (first.rows == 0 || (first.live == second.live && first.step_rows == second.step_rows));
}
template<class A, class B> inline int reusable_prefix(const A & seq, const std::vector<tqllm::ImageSpanKey> & seq_imgs, int snap,
                                                      const B & prompt, const std::vector<tqllm::ImageSpanKey> & cur_imgs) {
    const int n = reusable_prefix(seq, snap, prompt);
    return n > 0 && image_snapshot_matches(seq_imgs, cur_imgs, uint32_t(n)) ? n : 0;
}
// --prompt-cache with one sequence: a finished request leaves its state at `live` = prompt + output - 1 (every output token
// but the last was fed); `seq` = prompt ++ output. A chat's next turn repeats both (the shipped template keeps the empty
// think block), so it reuses [0, live) and reads only the new message; anything else falls back to the snapshot.
template<class A, class B> inline int reusable_from(const A & seq, int live, int snap, const B & prompt) {
    const int n = reusable_prefix(seq, live, prompt);
    return n ? n : reusable_prefix(seq, snap, prompt);
}
template<class A, class B> inline int reusable_from(const A & seq, const std::vector<tqllm::ImageSpanKey> & seq_imgs, int live, int snap,
                                                    const B & prompt, const std::vector<tqllm::ImageSpanKey> & cur_imgs) {
    const int n = reusable_prefix(seq, seq_imgs, live, prompt, cur_imgs);
    return n ? n : reusable_prefix(seq, seq_imgs, snap, prompt, cur_imgs);
}
// the rows a decode step keeps: the accepted ones, cut where max_tokens ends the request (the state then ends with the
// output; kept beyond it, a next turn could not reuse it)
inline int committed_rows(int accepted, int room) { return std::max(1, std::min(accepted, room)); }
// the lent layers the refill rebuilds from scratch: those that got a bank again during the prompt (built at mid-prefill size)
template <class Ready> inline std::vector<int> refill_rebuilds(const std::vector<int> & lent, Ready ready) {
    std::vector<int> r; for (int l : lent) if (ready(l)) r.push_back(l); return r;
}
// rows per step when a reused prefix's new part is read without a prefill plan (under 256 tokens, no bank borrowed):
// decode-size blocks, whose attention scratch beside full banks decode itself proves; one step of every new row at a long
// context did not fit (RTX 3090, 128K chat turn 3, 29 rows: the QSA gather's buffers out of memory with 237 MB free)
// A snapshot restore reads its tail with the step size the read that took the snapshot used (`tail_rows`, 0: the chunk):
// the same prompt again then gives the same text (8-row steps after a one-step first read changed it, and its copy drafts
// with it: 128K again 119 -> 93 tok/s), and a tail first read in 8-row steps never runs as one step beside full banks
// (128K turn 3 again, 29 rows in one step: out of memory).
inline int reused_read_rows(bool from_reply_state, int tail_rows, int new_tokens, int chunk) {
    if (from_reply_state && new_tokens < 256) return std::min(chunk, 8);
    return tail_rows > 0 && !from_reply_state ? std::min(chunk, tail_rows) : chunk;
}
// The rows a prompt's chunks are cut with (chunk_end in fn_engine_prefill.cpp): a turn prompt reads the plan's chunk on
// its message grid (the snapshot's tail rows do not apply), any other prompt reused_read_rows. Every user of the cut (the
// first chunk's early host prep, the layer-outer spans, the chunk loop) takes it from here: the host prep cut its first
// chunk with reused_read_rows for turn prompts too, so a chat resumed at a kept state whose read had another chunk
// (snap_rows_ of an earlier, shorter turn) prepared other tokens than the loop read ("prefill host prep was made for other
// tokens", HTTP 500: Qwen4-35B-A3B, 16384 of 114023 reused after a 32K turn; the idle prefill of long replies too).
inline int prompt_step_rows(bool turn, bool from_reply_state, int tail_rows, int new_tokens, int chunk) {
    return turn ? chunk : reused_read_rows(from_reply_state, tail_rows, new_tokens, chunk);
}
// --prompt-cache with one sequence: its kept K/V is sized for this request plus room for the next turn (the reply, up to
// max_tokens, and a new message), not for the slot context (a full context's state costs the banks 27 slots per layer on a
// 24 GB card). A turn that outgrows it prefills afresh at its own size.
inline size_t cached_sequence_rows(size_t prompt, size_t max_tokens, size_t slot_context) {
    const size_t need = prompt + max_tokens + 16;
    return std::min(slot_context, need + std::max<size_t>(4096, max_tokens + 2048));
}
// does the kept sequence (K/V capacity `kept_rows`) hold the next request?
inline bool kept_sequence_fits(size_t prompt, size_t max_tokens, size_t kept_rows) { return prompt + max_tokens + 16 <= kept_rows; }
// Quantized K/V (qsa-q8, qsa-q8q4): attention below the indexer budget reads a BF16 copy of the first rows (dense_k /
// dense_v, fn_layers.hpp), written as the rows are and only then. A sequence without it (a conversation taken back from
// the prompt park: the blob holds the quantized rows only; or one whose eager prefill passed the budget and freed it)
// allocated a new copy at its kept position, leaving every earlier row unwritten: attention read them and the next
// layer's router picked expert 256 of 256 ("mixed cache: expert out of range", 2 x V100 --split layer, np 2; the
// ranks then diverged and the server hung). Such a prefix is not reused: the prompt is read again from the start.
// dense_until: the first position whose attention no longer reads the copy (fn_layers' sparse_from_approx + 64).
inline bool kept_prefix_lacks_dense(int kept, int dense_until, bool quant_kv, bool has_dense) {
    return quant_kv && kept > 0 && kept < dense_until && !has_dense;
}
// The K/V bytes of a prefill plan's need that are already allocated: the sequence's resident K/V, but never more than the
// plan's context term (its need above the larger of the trunk and catch-up peaks)
inline size_t resident_kv_in_plan(size_t kv_device_bytes, size_t need, size_t peak) {
    return std::min(kv_device_bytes, need > peak ? need - peak : 0);
}
// The attention layers a prefill plan counts K/V for: every one, or under --split layer this rank's own (plus the MTP
// layer's when this rank drafts)
inline int plan_attention_layers(int all, int owned, bool split, bool mtp_here) { return split ? owned + (mtp_here ? 1 : 0) : all; }
// TQFN_KV_GROW_REPLY=1: a sequence's K/V is sized for its prompt and the first kReplyRows of its reply (plus the next-turn
// room cached_sequence_rows adds for that), and grows in place while the reply is written (reply_grow_rows, grow_kept)
// instead of mapping max_tokens rows up front: pi's max_tokens 16384 mapped prompt + 34.8K rows, ~500 MB a card per
// conversation (2 x V100, --split layer, qsa-q8), most of it never written.
constexpr size_t kReplyRows = 2048;
inline size_t reply_reserve_rows(size_t max_tokens, bool grow_reply) { return grow_reply ? std::min(max_tokens, kReplyRows) : max_tokens; }
// the rows to grow to before a decode step that writes up to `ahead` rows from `position` (0: the capacity holds it):
// by at least 8192 rows (or the step), never past what the request can still write nor the slot context
inline size_t reply_grow_rows(size_t position, size_t ahead, size_t remaining, size_t capacity, size_t slot_context) {
    constexpr size_t kMargin = 64, kStep = 8192;
    if (position + ahead + kMargin <= capacity || position + remaining + ahead + 8 <= capacity) return 0;
    const size_t most = std::min(slot_context, position + remaining + ahead + kMargin);
    const size_t want = std::min(most, std::max(capacity + kStep, position + ahead + kMargin));
    return want > capacity ? want : 0;
}
// when the K/V cannot grow: the tokens the reply may still take so that no step writes past the capacity
inline size_t reply_tokens_left(size_t position, size_t ahead, size_t capacity) {
    return position + ahead + 8 < capacity ? capacity - position - ahead - 8 : 0;
}
// TQFN_KV_GROW_REPLY set: 1 on, 0 off. Unset: on for a small card (#231: a 16 GB card keeps ~660 MB beside the expert
// banks; mapping a 16384-token reply up front failed every request without max_tokens with "attention KV page")
inline bool kv_grow_reply_default(const char * env, bool small_card) { return env && *env ? *env != '0' : small_card; }
inline bool kv_grow_reply_on(bool small_card) { return kv_grow_reply_default(std::getenv("TQFN_KV_GROW_REPLY"), small_card); }
// the K/V rows the kept sequence has for the next request: kept_rows when it holds it, else it grows (its rows copied, or
// more pages mapped) to the request plus room for the next turn, by a quarter at least so a long chat does not grow every
// turn, never past the slot context; 0: the slot does not hold the request. Reading the whole prompt again instead cost a
// 128K chat 64 s to the first token at the turn that outgrew its first turn's K/V (GB10 rc170d, reused: 0.3 s).
inline size_t kept_sequence_rows(size_t prompt, size_t max_tokens, size_t kept_rows, size_t slot_context) {
    if (kept_sequence_fits(prompt, max_tokens, kept_rows)) return kept_rows;
    if (prompt + max_tokens + 16 > slot_context) return 0;
    return std::min(slot_context, std::max(cached_sequence_rows(prompt, max_tokens, slot_context), kept_rows + kept_rows / 4));
}
// --prompt-cache keeps a sequence's state after its request for any slot count (it was several slots only: a chat on one
// slot read its whole conversation again every turn, 32K 11.3 s / 128K 46.7 s to the first token on an RTX 3090)
inline bool prompt_cache_keeps(bool prompt_cache, size_t slots) { return prompt_cache && slots >= 1; }
// The prompt park's byte budget at each park: what it holds (`held`, its spare export block included) plus half of the
// memory free above a reserve, at most a cap. Unified memory (GB10): `free_bytes` is the device's (= the system's) free
// memory, reserve 20 GB, cap 4 GB (at the edge one hung and needed a reboot). A discrete GPU parks in host RAM:
// `free_bytes` is the host memory this process can still take (MemAvailable within its cgroup), reserve max(10 GB, RAM / 8),
// cap min(RAM / 4, 16 GB). The discrete rule used the device's free memory before (an RTX 3090 has ~2 GB free beside its
// expert banks, below the 20 GB reserve), so nothing was ever parked there.
inline size_t park_budget_bytes(bool unified, size_t held, size_t free_bytes, size_t host_ram) {
    constexpr size_t GB = size_t(1) << 30;
    const size_t cap = unified ? 4 * GB : std::min(host_ram / 4, 16 * GB);
    const size_t keep = unified ? 20 * GB : std::max(10 * GB, host_ram / 8);
    const size_t extra = free_bytes > keep ? (free_bytes - keep) / 2 : 0;
    return std::min(cap, held + extra);
}
// The prompt park's default size (--prompt-park -1): 4 per slot, at least 8 (with one slot, the clients that take turns
// on it: an agent, a chat app and their sub-agents); its byte budget decides how many stay
inline int park_spaces(int asked, size_t slots) { return asked > 0 ? asked : std::max(8, 4 * int(slots)); }
// Host K/V before a prompt's new part is read: a layer-major chunk (256 new tokens or more) re-reads its whole context, so
// the old pages come back to the device, into the room its plan borrowed from the banks. A shorter new part (the same
// prompt again: kTail tokens) runs as decode steps, which read host rows through the gather, and no plan made room for
// it: the pages stay on the host (RTX 3090, a 123K prompt again with one slot: 224 MB came back into the last free
// memory and the first step failed for memory).
inline bool kv_back_for_prompt(int new_tokens, int chunk) { return new_tokens >= 256 && chunk >= 256; }
// Bytes per score of the QSA prefill's per-block score buffer (0: none). Only the grouped scalar kernel allocates it (fp32
// scores + row sums of the block's queries): the tensor-core kernel fuses the softmax and runs on sm_70 too (its mode-2
// path), so it is the kernel whenever the head grouping and dim fit it (qsa_tc_ok), unless the layer's K/V keeps pages in
// host memory through this prompt (fn_layers.hpp). The plans counted 8-byte (general plan) or 4-byte (sized plan, any card
// without mma.m16n8) scores on sm_70 for a buffer the prompt never allocates: 2 x V100 16 GB, Qwen4 16/2 heads, a
// 2048-query block, 513 MB a card in the arena the plan sizes.
// kv_to_device() may leave pages on the host when they do not fit: the scalar kernel then runs and allocates scores this
// counted as 0 (they come from the pool, so the prompt still runs; the plan is short by them).
inline size_t qsa_score_elem_bytes(bool qsa_active, bool tc_ok, bool kv_host_stays) { return qsa_active && (!tc_ok || kv_host_stays) ? 4 : 0; }
// The score bytes the chunk choice (tune_for) plans with: the rule above on cards without mma.m16n8, where it was measured
// (2 x V100); sm_80+ keeps the 8 bytes it planned with before, so its chunk, block and arena stay as they were.
inline size_t tune_score_elem_bytes(bool mma_m16n8, size_t rule) { return mma_m16n8 ? 8 : rule; }
// where the next prompt's state is kept: kTail before this prompt's end, when the new part is at least 2 x kTail
inline int snapshot_at(int prompt, int reused, int tail) { return prompt >= reused + 2 * tail ? prompt - tail : 0; }
// --prompt-cache, chat prompts (turn chunks, the rule of the qwen35 CUDA and Metal engines). The prefill kernels are not
// chunk-size invariant, so a turn resumed kTail before the last prompt's end (or after its reply) read other chunks than a
// cold read of the same prompt and its reply differed (RTX 3090, ISTA IQ3_XXS, 5-turn chat: 8 of 8 follow-ups). Prefill
// chunks restart at every message start instead, so a prompt's chunks are a property of its prefix: the same for a cold
// read and for one resumed at a message start. The state is kept at the prompt's last message start (its generation
// prompt), which the next turn shares whether or not the client sends the reply's reasoning back. Message starts before
// kTurnMin do not split: short chats keep their single pass (and keep no state).
constexpr int kTurnMin = 1024;
// positions p >= kTurnMin of the message-start token, ascending (none when the token is unknown)
template <class P> inline std::vector<int> turn_starts(const P & prompt, uint32_t im_start) {
    std::vector<int> out;
    if (im_start == ~0u) return out;
    for (size_t p = kTurnMin; p < prompt.size(); ++p) if (uint32_t(prompt[p]) == im_start) out.push_back(int(p));
    return out;
}
// a chat prompt: it holds the message-start token anywhere
template <class P> inline bool turn_prompt(const P & prompt, uint32_t im_start) {
    if (im_start == ~0u) return false;
    for (const auto t : prompt) if (uint32_t(t) == im_start) return true;
    return false;
}
// the end of the chunk that begins at t: the grid of `chunk` restarts at each message start
inline int turn_chunk_end(const std::vector<int> & starts, int t, int prompt, int chunk) {
    const auto next = std::upper_bound(starts.begin(), starts.end(), t);
    const int seg = next == starts.begin() ? 0 : *(next - 1);
    int64_t end = int64_t(seg) + int64_t((t - seg) / chunk + 1) * chunk;
    if (next != starts.end()) end = std::min<int64_t>(end, *next);
    return int(std::min<int64_t>(end, prompt));
}
// where a turn prompt keeps its state: its last message start, when past `from` (the position the prefill resumed at)
inline int turn_kept_at(const std::vector<int> & starts, int from) { return !starts.empty() && starts.back() > from ? starts.back() : 0; }
// Short turn chunks (a follow-up message, a short answer, the generation prompt: under kTurnShort tokens) are read as
// decode steps of kTurnStep rows from the chunk's start, in a cold read and in a resumed turn alike; longer ones run
// layer-major. A follow-up then needs no prefill plan: no bank is lent, nothing streams (RTX 3090, ISTA IQ3_XXS, 30K chat:
// 24-token follow-ups 2.5 s layer-major). kTurnShort is the layer-major floor (kLayerMajorChunkMin); kTurnStep is the
// decode-size block a reused part already used (reused_read_rows: one step of every row did not fit at 128K).
constexpr int kTurnShort = 256, kTurnStep = 8;
// A short chunk after the prompt's first one runs as decode steps, which build the lent layers' banks until the device is
// full: while banks are lent and the MTP bank is still cleared for the prompt, it comes back before that chunk (16 GB
// V100, --prompt-cache on, 7.6K prompt in 2048 chunks + a 5-token tail: the tail's banks took 10.5 GB, MTP upload OOM).
inline bool restore_mtp_before_step_chunk(int rows, bool after_first, bool banks_lent, bool mtp_cleared) {
    return rows < kTurnShort && after_first && banks_lent && mtp_cleared;
}
// The second state a turn prompt keeps: the last chunk-grid boundary inside the message that holds position upto - 1
// (upto: the kept message start, or the prompt's end), past `from`. A longer version of that message (more text pasted
// into the same message, a document sent again with more of it) resumes there and reads the chunks a cold read reads,
// since the grid counts from the message's own start. 0 when the message has no inner boundary.
inline int turn_grid_kept_at(const std::vector<int> & starts, int from, int upto, int grid) {
    if (grid <= 0 || upto <= 1) return 0;
    const auto next = std::upper_bound(starts.begin(), starts.end(), upto - 1);
    const int seg = next == starts.begin() ? 0 : *(next - 1);
    const int g = seg + (upto - 1 - seg) / grid * grid;
    return g > seg && g > from ? g : 0;
}
// The third state a turn prompt keeps: the last selection-block boundary inside that message, when it falls inside a grid
// chunk (it is taken there while the chunk's layers run, prefill_layer state_cut). The bits do not depend on where a chunk
// boundary sits as long as every boundary is a multiple of the block from the message start (2x RTX 3090, ISTA IQ3_S: 8K and
// 10K grids read 32K and 64K alike, a 12032 grid did not), so a longer message resumes there and still reads as cold.
// 0 when that boundary is the grid's own (turn_grid_kept_at keeps it) or not past `from`.
inline int turn_block_kept_at(const std::vector<int> & starts, int from, int upto, int grid, int block) {
    if (grid <= 0 || block <= 0 || grid % block || upto <= 1) return 0;
    const auto next = std::upper_bound(starts.begin(), starts.end(), upto - 1);
    const int seg = next == starts.begin() ? 0 : *(next - 1);
    const int g = seg + (upto - 1 - seg) / block * block;
    return g > seg && g > from && (g - seg) % grid ? g : 0;
}
// --split layer, one sequence: the turn-chunk grid. A constant of the server like the plan's grid (a turn's chunks must
// not depend on its length), sized for the two-rank pipeline: the chunk split_prefill_chunk picks at 32K. 2x RTX 3090,
// ISTA IQ3_S, 32K: first token 8.4 s in 8K chunks, 8.9 s in the 16K plan grid.
constexpr int kSplitTurnGrid = 8192;
// the end of the piece of a turn prompt that begins at t (a whole chunk, or a kTurnStep step of a short chunk)
inline int turn_piece_end(const std::vector<int> & starts, int t, int prompt, int chunk) {
    const int e = turn_chunk_end(starts, t, prompt, chunk);
    const auto next = std::upper_bound(starts.begin(), starts.end(), t);
    const int seg = next == starts.begin() ? 0 : *(next - 1), cs = seg + (t - seg) / chunk * chunk;  // the chunk's start
    return e - cs < kTurnShort ? std::min(e, cs + ((t - cs) / kTurnStep + 1) * kTurnStep) : e;
}
// --turn-chunks fast: the piece of a turn prompt that begins at t is the plain chunk grid from where the read starts, cut at
// the kept message start (the next turn resumes there). A read of under kTurnShort tokens in all (a follow-up message) runs as
// kTurnStep-row decode steps, as in exact mode; a shorter piece of a longer read (the part before the kept start) in one.
// Restarting the chunks at every message start (exact) makes a chat of many short messages many short chunks: each one
// re-reads the layers' weights and streams the lent experts again (RTX 3090, 33K tokens in 200 messages: 61 s exact, 6.8 s
// fast; one 35K message: 7.0 s). Fast reads a resumed turn in other chunks than a cold read of the same prompt, so the
// two can differ in their last bits (and the reply after them); the kept states and their reuse are the same.
inline int turn_fast_piece_end(int from, int t, int prompt, int chunk, int kept) {
    int e = std::min(prompt, t + chunk);
    if (kept > t && kept < e) e = kept;
    return prompt - from < kTurnShort ? std::min(e, t + kTurnStep) : e;
}
// --turn-chunks fast: does [from, prompt) hold a layer-major piece (kTurnShort tokens or more before or after the kept start)
inline bool turn_fast_has_long(int from, int prompt, int kept) {
    const int before = kept > from ? kept - from : 0, after = prompt - std::max(kept, from);
    return before >= kTurnShort || after >= kTurnShort;
}
// does [from, prompt) (from: a message start or 0) hold a layer-major chunk: a message part of kTurnShort tokens or more
inline bool turn_has_long(const std::vector<int> & starts, int from, int prompt) {
    int b = from;
    for (const int s : starts) if (s > from && s < prompt) { if (s - b >= kTurnShort) return true; b = s; }
    return prompt - b >= kTurnShort;
}
// the chunk a turn prompt's new part plans with: under 2048 tokens its own length (256-token steps), so a follow-up
// message borrows no bank for a 2K chunk's buffers; the chunks themselves still follow turn_chunk_end
inline int turn_min_chunk(int new_tokens) { return new_tokens < 2048 ? std::max(256, (new_tokens + 255) / 256 * 256) : 2048; }
// the smallest chunk prefill_choice may step down to: never above the chunk it starts from (it refuses a start below its
// floor: with --prefill-chunk 1024 a chat prompt of 2048+ new tokens started at 1024 with a 2048 floor and failed every
// time, "no tokens or no chunk"). A smaller configured chunk is kept, as for plain prompts and the turn grid.
inline int prefill_min_chunk(int chunk, int new_tokens, bool turn) {
    return turn ? std::min(turn_min_chunk(new_tokens), chunk) : std::min(2048, chunk);
}

// The pinned residual buffer of a multi-chunk prefill (prompt x width floats) is pinned once at start-up when the host
// easily holds it: four times its size available and at most a tenth of RAM. Pinning it per request cost a 32K prompt
// 0.72 s of time to first token (cudaMallocHost of 1.6 GB beside an 80 GB pinned expert pack), more at 128K. On unified
// memory (GB10) pinned host memory is the GPU's memory, so there it also has to leave kUnifiedFloor available after it
// (cudaMemGetInfo reads ~1 GB free after warm-up there; the page cache is what gives way). GB10 Flash-Next 128K, 11-18:
// pinning 4.3 GB inside the first long request took 2.2 s of its time to first token, beside 60 GB available.
constexpr size_t kUnifiedFloor = size_t(20) << 30;
// --prompt-cache without the option (owner 11-18: Strata keeps the conversation by default, so do we): on whenever the
// memory fits it, --exact on too (a reused turn equals a fresh read up to the reuse point). Discrete cards: on; the kept
// sequence is the slot's own K/V, sized for the request and the next turn (cached_sequence_rows), read afresh when
// outgrown, and parked states have their own byte budget. Unified memory (GB10): on when a kept conversation's K/V
// (kept_bytes, the full context) per slot still leaves kUnifiedFloor available. GB10 Flash-Next, 11-18: the same 32K
// prompt again 16.1 -> 0.21 s to the first token, 128K 65.5 -> 0.25 s (Strata 0.2.15: 0.49 / 1.68 s).
inline bool prompt_cache_by_fit(bool asked, bool asked_value, bool unified_memory, size_t slots, size_t available, size_t kept_bytes) {
    if (asked) return asked_value;
    return !unified_memory || available >= kept_bytes * std::max<size_t>(1, slots) + kUnifiedFloor;
}
// Whether a multi-chunk prefill copies its wide residual rows (hc x hidden fp32, 40 KB per token) to the pinned host
// buffer for an MTP catch-up after the trunk. The rank that runs the head writes the MTP layer's keys / values with each
// chunk from the rows still on the device (kv_inline in fn_engine_prefill.cpp) whenever the chunk is layer-major (256
// tokens or more, which prefill_plan.hpp requires), and the other ranks run no MTP layer: so the buffer is only filled
// for a head with chunks below 256. Neither the start-up pin nor a request allocates it otherwise (pinned at start, by
// pin_residual_at_start, it held 1.3 GB at a 32K context, 2.7 GB at 64K, 5.4 GB at 131K that nothing read).
constexpr int kLayerMajorChunkMin = 256;  // the smallest chunk of a multi-chunk prefill (prefill_chunk_bytes refuses less)
inline bool prefill_residuals_on_host(bool head_here, int chunk) { return head_here && chunk < kLayerMajorChunkMin; }
inline bool pin_residual_at_start(size_t bytes, size_t host_ram, size_t available, bool unified_memory) {
    if (!bytes || bytes > available / 4 || bytes > host_ram / 10) return false;
    return !unified_memory || available >= bytes + kUnifiedFloor;
}

// Host K/V for positions older than TQFN_KV_HOST_KEEP (32768): on by default for discrete GPUs with VMM pages (RTX 3090,
// 256K: 52-56 -> 65-71 tok/s; contexts up to 2 x 32K move nothing), off on unified memory (GB10: host and device memory are
// the same). env (TQFN_KV_HOST) "0" / "1" forces it either way; unset, empty or "auto" (the documented default) keeps the
// GPU's default (#224: atoi("auto") == 0 turned it off on a 16 GB 5080 and decode ran out of memory at 75K).
inline bool kv_host_forced(const char * env) { return env && *env && std::strcmp(env, "auto") != 0; }
inline bool kv_host_on(const char * env, bool vmm, bool unified) {
    if (kv_host_forced(env)) return std::atoi(env) != 0 && vmm;
    return vmm && !unified;
}

// Tail skip runs in --exact off (idea: Strata's route-tail-skip; --exact on never skips): each token's ranks R and lower of
// the top-k (tail_skip_targets, per token). One card: R = 8, the skip saves expert copies (3090, 1.9.0 hash prompts: decode
// as the old rule, ranks 9 / 10 lose 5-13 %); KLD vs exact 0.066. --split layer: R = 10, each rank's banks hold its layers'
// hot experts and a skipped expert is read anyway for another row, so the step time is the same for R 8-10 (2x 3090 32K:
// 22.0-22.6 ms) and only quality moves: KLD vs exact 0.066 (R 8) / 0.043 (9) / 0.025 (10). (11-19: KLD 0.022 and decode
// +21-30 % on one 3090 were for the old non-resident-only block rule, which was not deterministic.)
constexpr int kTailSkipRank = 8, kTailSkipRankSplit = 10;
inline int tail_skip_rank(bool exact, bool split = false) { return exact ? 0 : split ? kTailSkipRankSplit : kTailSkipRank; }
// A skipped assignment (weight 0) never becomes a CPU miss pool column: its output is multiplied by 0, and its target, the
// token's first choice, is already the token's own column when it is missed (a second column of the same (token, expert)
// is wasted work, and n rows x topk duplicates overflow the pool job's 64 columns). When that target goes to the CPU the
// skipped assignment takes the same resident placeholder.
inline bool cpu_column(bool skipped, bool runs_on_cpu) { return runs_on_cpu && !skipped; }
// Approximate tail skip (tail_skip_rank; idea: Strata's route-tail-skip): per assignment of routed (tokens x topk ids), the
// replacement expert or -1 to keep. A token's assignments of rank R or lower (0-based R - 1 and up) go to its first choice
// (rank 0, always computed) with weight 0. Per token, so a row's output does not depend on the other rows of its verify
// block (verify stays batch-invariant: the text does not depend on the draft count) nor on the banks. Until 11-29 an expert
// was skipped only when it was not resident and every row of the block ranked it R-th or lower: the same request twice
// on one server answered differently (2x 3090: other banks, and a first verify block of 2 rows instead of 6). An expert
// some row keeps is read anyway, so the bytes read per call are the same as with the block rule.
// Skipped assignments' weight: false = 0 and the token's other weights unchanged (Strata's route-tail-skip); true = the
// other weights scaled so the token's sum stays 1 (the router's top-k weights are renormalised to sum 1).
constexpr bool kTailSkipRenorm = false;
inline std::vector<int> tail_skip_targets(const std::vector<int> & routed, int topk, int r) {
    std::vector<int> out(routed.size(), -1);
    if (r <= 0 || topk <= 0) return out;
    for (size_t a = 0; a < routed.size(); ++a)
        if (int(a % size_t(topk)) >= r - 1) out[a] = routed[a / size_t(topk) * size_t(topk)];
    return out;
}

// Adaptive draft length: draft again only while the last draft's top probability reaches tau (tau <= 0: fixed count).
inline bool keep_drafting(float tau, float last_draft_probability) { return !(tau > 0.f && last_draft_probability < tau); }
// One sequence's MTP tau. 0.9 cut the 32K answer's chain to one draft in 46 % of its steps (2.82 tokens per step against
// Strata's 3.71; an extra draft costs ~2 ms of verify, a kept token is worth ~7 ms). 2x 3090, interleaved A/B, same text:
// 0.75 32K 140 -> 153 tok/s, short code +1-5 %, chats +1-3 %; 0.6 lost 3-4 % on json, 0.3 / fixed 5 drafts lost 6-9 % on chats.
constexpr float kDraftTau = 0.75f;
// Adaptive MTP tau: 35B MoEs (<= 256 experts) on discrete cards above Volta keep 0.88; Volta small cards (sm_70)
// measured best at 0.80 (~0.75-0.82) balancing accepted drafts against PCIe expert miss latency; SM121 unified
// memory (GB10) measured best at kDraftTau (0.75) where all experts are resident and extra drafts pay off.
inline float mtp_draft_tau(int cc, int experts, bool unified = false) {
    if (experts > 256 || (cc >= 120 && unified)) return kDraftTau;
    return (cc / 10 == 7) ? 0.80f : 0.88f;
}
// DFlash2 chain cut (Dflash2Drafter::set_tau: a chain stops at its first draft below this probability among its position's 16
// best). With every expert resident (GB10) each further verify row reads more distinct experts, so unsure drafts cost more
// than they keep: 0.35 (Strata's CUDA --draft-conf). Discrete cards keep the full chain (0.9 lost 10 % on 2x 4090, 11-14).
constexpr float kDflashTauResident = 0.35f;
inline float dflash_tau(bool every_expert_resident) {
    return every_expert_resident ? kDflashTauResident : 0.f;
}
inline bool dflash_use_dcut(bool) {
    return false;
}

struct DflashCutState {
    static constexpr int kMaxR = 16;
    float draft_ms = 1.33f;
    float verify_ms[kMaxR]{6.4f, 6.95f, 7.5f, 8.0f, 8.5f, 9.0f, 9.45f, 9.85f,
                           10.25f, 10.65f, 11.05f, 11.45f, 11.85f, 12.25f, 12.65f, 13.05f};
    bool warm_v[kMaxR]{};
    bool seen_v[kMaxR]{};
    int d_calls = 0;
    float gamma = 0.85f;
    float slope_frac = 0.055f;
    bool calibrated_grid = false;

    void seed_unified() {
        static constexpr float kUnifiedVerify[kMaxR] = {
            7.2f, 13.5f, 16.5f, 18.8f, 20.6f, 22.1f, 23.4f, 24.5f,
            25.8f, 27.1f, 28.4f, 29.7f, 31.0f, 32.3f, 33.6f, 34.9f};
        for (int k = 0; k < kMaxR; ++k) verify_ms[k] = kUnifiedVerify[k];
        slope_frac = 0.105f;
    }

    int select_verify_len(const float * confs, int n_confs, int r_min = 1) const {
        const int max_r = std::min(kMaxR, 1 + std::max(0, n_confs));
        r_min = std::clamp(r_min, 1, max_r);
        int best_r = r_min;
        float best_rate = -1.f;
        float surv = 1.f;
        float exp_toks = 1.f;
        for (int r = 1; r <= max_r; ++r) {
            if (r >= 2) {
                const float c = std::clamp(confs[r - 2], 0.01f, 1.f);
                surv *= std::pow(c, gamma);
                exp_toks += surv;
            }
            if (r >= r_min) {
                const float cost = std::max(0.1f, draft_ms + verify_ms[r - 1]);
                const float rate = exp_toks / cost;
                if (rate > best_rate) { best_rate = rate; best_r = r; }
            }
        }
        return best_r;
    }

    void observe(float d_ms, int r, float v_ms, const float * confs, int n_confs, int acc_drafts) {
        if (d_ms > 0.01f) {
            if (d_calls == 2) draft_ms = d_ms;
            else if (d_calls > 2 && d_ms < 2.2f * draft_ms) draft_ms += 0.15f * (d_ms - draft_ms);
            ++d_calls;
        }
        if (r >= 1 && r <= kMaxR && v_ms > 0.1f) {
            if (!warm_v[r - 1]) {
                warm_v[r - 1] = true;
            } else if (!calibrated_grid) {
                const float slope = slope_frac * v_ms;
                for (int k = 0; k < kMaxR; ++k) verify_ms[k] = std::max(0.5f, v_ms + float(k - (r - 1)) * slope);
                calibrated_grid = true;
                seen_v[r - 1] = true;
            } else if (!seen_v[r - 1]) {
                verify_ms[r - 1] = v_ms;
                seen_v[r - 1] = true;
            } else if (v_ms < 2.2f * verify_ms[r - 1]) {
                verify_ms[r - 1] += 0.15f * (v_ms - verify_ms[r - 1]);
            }
        }
        if (r >= 2 && confs && n_confs >= r - 1) {
            float surv = 1.f, pred = 0.f;
            for (int k = 0; k < r - 1; ++k) {
                surv *= std::pow(std::clamp(confs[k], 0.01f, 1.f), gamma);
                pred += surv;
            }
            gamma = std::clamp(gamma + 0.05f * (pred - float(std::max(0, acc_drafts))), 0.35f, 1.8f);
        }
    }
};

// Copy drafts: the continuation (up to max_len tokens) after the latest earlier occurrence of the context's last n
// tokens, searched in the context itself, then in earlier requests (latest first); empty when none. Exact: the verify
// keeps only what the model itself emits, so only the tokens per step change.
inline std::vector<int> copy_draft(const std::vector<int> & ctx, const std::vector<const std::vector<int> *> & history, int n, int max_len) {
    if (n <= 0 || max_len <= 0 || int(ctx.size()) < n) return {};
    const size_t n_u = size_t(n);
    const int * tail = ctx.data() + ctx.size() - n_u;
    const int t_last = tail[n - 1];
    auto search = [&](const std::vector<int> & s, int last_start) -> std::vector<int> {
        for (int i = last_start; i >= 0; --i) {
            const size_t b = size_t(i) + n_u;
            if (b >= s.size() || s[b - 1] != t_last) continue;
            if (!std::equal(tail, tail + n, s.data() + i)) continue;
            const size_t e = std::min(s.size(), b + size_t(max_len));
            std::vector<int> out(e - b);
            for (size_t j = 0; j < e - b; ++j) out[j] = s[b + j];
            return out;
        }
        return {};
    };
    if (auto d = search(ctx, int(ctx.size()) - n - 1); !d.empty()) return d;
    for (const auto * h : history) if (h && int(h->size()) > n) if (auto d = search(*h, int(h->size()) - n - 1); !d.empty()) return d;
    return {};
}

// Incremental 3-gram index matching copy_draft(..., n=3, ...) in O(1) per decode step for long contexts.
class CopyIndex {
public:
    static constexpr size_t kBuckets = 1u << 17;  // 131072 buckets (512 KB when active)
    static constexpr size_t kMinIndexLen = 256;

    void reset() {
        head_.clear();
        prev_.clear();
        indexed_ = 0;
        anchor0_ = 0;
        anchor_last_ = 0;
        anchored_ = false;
    }

    static uint32_t hash3(int a, int b, int c) {
        uint64_t h = uint32_t(a) * 0x9e3779b185ebca87ull;
        h ^= uint32_t(b) * 0xc2b2ae3d27d4eb4full;
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
        h ^= uint32_t(c) * 0x165667b19e3779f9ull;
        return uint32_t(((h ^ (h >> 27)) * 0x94d049bb133111ebull) >> 32);
    }

    void sync(const std::vector<int> & toks) {
        if (toks.size() < kMinIndexLen) {
            if (indexed_ > 0) reset();
            return;
        }
        const size_t want = toks.size() - 3;
        if (indexed_ > want || (anchored_ && (toks[0] != anchor0_ || (indexed_ > 0 && toks[indexed_ - 1] != anchor_last_)))) {
            head_.assign(kBuckets, -1);
            prev_.clear();
            indexed_ = 0;
            anchored_ = false;
        } else if (head_.empty()) {
            head_.assign(kBuckets, -1);
        }
        if (want == indexed_) return;
        if (!anchored_) {
            anchor0_ = toks[0];
            anchored_ = true;
        }
        prev_.resize(want);
        for (size_t i = indexed_; i < want; ++i) {
            const uint32_t b = hash3(toks[i], toks[i + 1], toks[i + 2]) & uint32_t(kBuckets - 1);
            prev_[i] = head_[b];
            head_[b] = int32_t(i);
        }
        indexed_ = want;
        anchor_last_ = indexed_ > 0 ? toks[indexed_ - 1] : 0;
    }

    int find_last(const std::vector<int> & toks, int last_start, int t0, int t1, int t2) const {
        if (last_start < 0) return -1;
        if (toks.size() < kMinIndexLen || head_.empty() || indexed_ == 0 || size_t(last_start) >= indexed_) {
            for (int i = last_start; i >= 0; --i) {
                if (toks[size_t(i) + 2] == t2 && toks[size_t(i) + 1] == t1 && toks[size_t(i)] == t0) return i;
            }
            return -1;
        }
        const uint32_t b = hash3(t0, t1, t2) & uint32_t(kBuckets - 1);
        int i = head_[b];
        int steps = 0;
        while (i >= 0) {
            if (i <= last_start && toks[size_t(i) + 2] == t2 && toks[size_t(i) + 1] == t1 && toks[size_t(i)] == t0)
                return i;
            if (++steps >= 64) {
                for (int j = std::min(last_start, i - 1); j >= 0; --j) {
                    if (toks[size_t(j) + 2] == t2 && toks[size_t(j) + 1] == t1 && toks[size_t(j)] == t0) return j;
                }
                return -1;
            }
            i = prev_[size_t(i)];
        }
        return -1;
    }

private:
    std::vector<int32_t> head_;
    std::vector<int32_t> prev_;
    size_t indexed_ = 0;
    int anchor0_ = 0;
    int anchor_last_ = 0;
    bool anchored_ = false;
};

struct CopyHistoryEntry {
    std::vector<int> toks;
    mutable CopyIndex idx;
};

inline std::vector<int> copy_draft_extended_indexed(const std::vector<int> & ctx, CopyIndex & ctx_idx,
                                                    const std::vector<int> & ext,
                                                    const std::vector<CopyHistoryEntry> & history, int max_len) {
    const size_t n = ctx.size(), d = ext.size(), m = n + d;
    if (max_len <= 0 || m < 4) return {};
    auto tok_at = [&](size_t idx) -> int { return idx < n ? ctx[idx] : ext[idx - n]; };
    const int t0 = tok_at(m - 3), t1 = tok_at(m - 2), t2 = tok_at(m - 1);
    auto extract = [&](int start) -> std::vector<int> {
        const size_t b = size_t(start) + 3;
        const size_t e = std::min(m, b + size_t(max_len));
        std::vector<int> out(e - b);
        for (size_t j = 0; j < e - b; ++j) out[j] = tok_at(b + j);
        return out;
    };
    const int boundary_lo = std::max(0, int(n) - 3);
    for (int i = int(m) - 4; i >= boundary_lo; --i) {
        if (tok_at(size_t(i) + 2) == t2 && tok_at(size_t(i) + 1) == t1 && tok_at(size_t(i)) == t0) return extract(i);
    }
    if (n >= 4) {
        ctx_idx.sync(ctx);
        if (const int i = ctx_idx.find_last(ctx, int(n) - 4, t0, t1, t2); i >= 0) return extract(i);
    }
    for (auto it = history.rbegin(); it != history.rend(); ++it) {
        if (it->toks.size() < 4) continue;
        it->idx.sync(it->toks);
        if (const int i = it->idx.find_last(it->toks, int(it->toks.size()) - 4, t0, t1, t2); i >= 0) {
            const size_t b = size_t(i) + 3;
            const size_t e = std::min(it->toks.size(), b + size_t(max_len));
            return std::vector<int>(it->toks.begin() + long(b), it->toks.begin() + long(e));
        }
    }
    return {};
}

inline std::vector<int> copy_draft_indexed(const std::vector<int> & ctx, CopyIndex & ctx_idx,
                                           const std::vector<CopyHistoryEntry> & history, int max_len) {
    static const std::vector<int> kEmpty;
    return copy_draft_extended_indexed(ctx, ctx_idx, kEmpty, history, max_len);
}

// The draft head (the draft-vocabulary rows of the LM head, read by every MTP catch-up and draft) as Q4_0 when the file's
// head is wider (F32 / F16 / BF16 / Q8_0 / Q5_x / Q6_K): drafts only change how many tokens a step keeps, never the verified
// text (the verify reads the full head as stored). 3090, UD-IQ4_XS (Q6_K head, 65K rows): 130 us per MTP call at Q6_K.
inline bool draft_head_as_q4_0(uint32_t gguf_type) {
    return gguf_type == 0 || gguf_type == 1 || gguf_type == 30 || gguf_type == 8 || gguf_type == 6 || gguf_type == 7 ||
           gguf_type == 13 || gguf_type == 14;
}

// Coupled draft pick (sampled requests, fn_coupled_pick): the draft head keeps the tokens whose probability is at least this
// share of its top token's before the Gumbel argmax, standing in for the target's top-k / top-p cut (a draft outside the
// target's kept set can never be its draw). ln of the share; no cut (every token competes) for a whole-vocabulary request.
// The cut only changes how often a draft is kept, never the output's distribution.
constexpr float kCoupledDraftShare = 0.02f;
inline float coupled_draft_log_cut(int top_k, float top_p) {
    return (top_k > 0 || top_p < 1.f) ? std::log(kCoupledDraftShare) : -std::numeric_limits<float>::infinity();
}
// Copy windows (one sequence, MTP): a copy continuation longer than the MTP's window verifies 8 or 16 rows (two more graph
// sizes, not one per length; Strata's lookup windows are the same sizes) while this request's copies keep being taken whole; otherwise
// the MTP's window. A copy-heavy answer (code repeating its names, a summary quoting its document) then takes up to 16
// tokens a step; a missed wide window costs ~2x a step, so one miss halves the rate and three whole takes restore it.
constexpr int kCopyWideMid = 7, kCopyWideMax = 15;
constexpr float kCopyWideRate = 0.9f;
// --exact on allows up to 8 verify rows (kCopyWideMid = 7 drafts): 8-row verifies are exact-text-identical to 2..5 rows.
inline int copy_window(int copy_len, int drafts, float copy_rate, bool exact) {
    if (copy_len <= drafts || copy_rate < kCopyWideRate) return std::min(copy_len, drafts);
    if (!exact && copy_len >= kCopyWideMax) return std::max(drafts, kCopyWideMax);
    return std::max(drafts, copy_len >= kCopyWideMid ? kCopyWideMid : drafts);
}
// the copy rate: per copy step, half the old rate plus half the share of its drafts kept (1 at a request's start)
inline float copy_rate_after(float rate, int offered, int kept) {
    return offered > 0 ? 0.5f * rate + 0.5f * float(kept) / float(offered) : rate;
}

// An MTP GGUF that repeats a trunk tensor outside its MTP block (llama.cpp's Qwen4 MTP file carries token_embd / output
// copies): the trunk's copy serves when type and shape agree; a differing copy is an error (which would the MTP use?).
inline bool mtp_copy_of_trunk(uint32_t trunk_type, const std::vector<uint64_t> & trunk_ne, uint32_t mtp_type, const std::vector<uint64_t> & mtp_ne) {
    return trunk_type == mtp_type && trunk_ne == mtp_ne;
}

// Rows a decode layer call may have for the CPU expert pool to serve its misses (its pinned input / output buffers).
constexpr int kCpuPoolRows = 4;
// Discrete cards (--exact off, miss-driven pool): any decode block up to batch_drafts' max_rows, so batched np > 1 steps
// use the pool too (with the small-card limit of 4 rows np 2+ never did: every miss went over PCIe).
constexpr int kCpuPoolMaxRows = 64;
// The pool's row budget for a decode layer call, 0 when no pool runs (decode_rules.hpp cpu_miss_threads). The miss-driven
// pool on a small card keeps the 4-row block it was measured with; a discrete card takes any block (layout only, exact).
inline int cpu_pool_rows(int pool_threads, bool small_card) { return pool_threads <= 0 ? 0 : (small_card ? kCpuPoolRows : kCpuPoolMaxRows); }

// One sequence's draft count. Without a CPU expert pool: adaptive length, up to 5 drafts (3090 chat +0.6 %, 32K +3 %).
// With one (small cards): the verify block must fit the pool's rows, or every miss of the step goes over PCIe instead
// (12 GB 3090: 5 drafts 44.8 / 44.6 tok/s, 3 drafts 49-50). pool_rows = the pool's row budget (0: no pool).
// Every expert resident (GB10): a longer block costs no copies, so up to 7 drafts (an 8-row block still runs in the layer
// graphs); GB10 np 1 at 5 drafts ended 27 of 123 steps with every draft kept.
struct DraftPlan { int drafts; bool adaptive; };
// A discrete card's pool takes blocks of up to kCpuPoolMaxRows rows, which no draft count reaches: it keeps the adaptive
// block (11-19: the 4-row cap held a discrete 3090 with the pool to 3.4 tokens per step on json instead of 4.4).
inline DraftPlan one_sequence_drafts(int manifest_drafts, int pool_rows, bool every_expert_resident = false) {
    if (manifest_drafts < 1) return {manifest_drafts, false};
    const int adaptive = std::max(manifest_drafts, every_expert_resident ? 7 : 5);
    if (pool_rows > 0 && pool_rows < adaptive + 1) return {std::min(manifest_drafts, std::max(pool_rows - 1, 1)), false};
    return {adaptive, true};
}
// One sequence after slots=auto sized the banks: every expert resident (GB10: 512 of 512) drafts as a pinned slots=512
// manifest does; the count chosen at load came before the slots were known (GB10 decode 104 instead of 122 tok/s).
inline int auto_slot_drafts(int manifest_drafts, int chosen, int slots, int experts, int pool_rows) {
    if (pool_rows > 0 || slots < experts) return chosen;
    return std::max(chosen, one_sequence_drafts(manifest_drafts, 0, true).drafts);
}
// The plan a single sequence's request actually gets: the pool's row limit applies only while the pool serves the misses
// (cpu_miss_threads: --exact off, or TQFN_CPU_MISS above 0, and a trunk expert format supported by CpuMissPool). A 16 GB
// card that must run exact (107 of 512 experts resident) or runs an unsupported trellis format keeps the adaptive block of
// one_sequence_drafts (11-11: 1.2K / 8.5K / 25.3K decode 78.6 / 77.0 / 66.6 -> 89.3 / 87.2 / 72.0 tok/s, the same 192
// greedy tokens; the pool's 3-draft cap was what held it to 4 rows).
inline DraftPlan sequence_drafts(int manifest_drafts, bool exact, int env_threads, int cores, bool every_expert_resident = false,
                                 bool small_card = true, bool host_tier = false, bool trunk_cpu_fmt = true, bool trunk_cpu_auto = true);

// CPU-owned experts (small cards, F26): a fixed eighth of each layer's experts, a pure function of (layer, expert), runs
// on the CPU expert pool and is kept out of the GPU banks; every other expert runs on the GPU, resident or not. Which
// device computes an expert (AVX2 fp32 dots vs the GPU kernels: last-bit differences that flip a near-tie) then does not
// depend on what is resident, and neither does the greedy text (12 GB: the pool computing whatever missed made the same
// 16K prompt twice differ). Owned experts in the banks only took slots decode never used (ec0cf00: -2 tok/s).
inline bool cpu_owned(int layer, int expert) { return (uint32_t(expert) * 2654435761u + uint32_t(layer) * 40503u) >> 29 == 0; }
// Miss-driven (discrete cards, --exact off): whatever is not resident runs on the CPU pool, up to cpu_miss_budget distinct
// experts per layer call, so its bytes never cross PCIe (Strata: ~93 % of misses on the CPU). The static partition above
// made the pool compute a fixed eighth of all experts, hot ones included, while the other misses still went over PCIe:
// 3090 np 1, 14 threads, 11-03: 71-86 vs 89-105 tok/s without the pool, 40 vs 45 GB of copies per 384 tokens. Which
// device computes an expert then depends on residency: not reproducible run to run (F26), acceptable only off exact.
inline bool runs_on_cpu(int layer, int expert, bool resident, bool pool_serves_call, bool miss_driven = false) {
    if (!pool_serves_call) return false;
    return miss_driven ? !resident : cpu_owned(layer, expert);
}
// Distinct missed experts per decode layer call the pool takes (the rest are PCIe misses): what it finishes while the GPU
// runs the hits. 5950X, 14 threads: ~0.1 ms per expert (tests/cpu_miss_perf); a 3090 decode layer call ~0.55 ms (np 1,
// 4-row verify, ~26 ms per step over 48 layers): 4 experts.
// CPU miss pool threads: TQFN_CPU_MISS (env_threads >= 0) wins; else --exact off runs the pool on every card with
// min(15, cores / 2 - 1) threads, --exact on runs none (11-12: running the owned set under --exact on a 16 GB card cut the
// 25.3K decode 72.0 -> 63.6 tok/s, so it stays off; see REPORT.md round 3)
// A small card serving several requests at once (--np > 1) runs no pool (G2, 11-13): the pool's CPU threads saturating host
// memory beside the expert cache's copy-engine DMA faulted the GPU on a 12 GB 3090 (Xid 31 / 32; reproduced without tqLLM:
// docs ISSUE-12gb-np4-g2), and the pool did not pay at np 4 there. One request keeps it.
// TQFN_CPU_MISS as cpu_miss_threads' env_threads: its value, -1 when unset
inline int cpu_miss_env() { const char * v = std::getenv("TQFN_CPU_MISS"); return v ? std::atoi(v) : -1; }
// The pool's kernels are AVX2 (fn_cpu_experts.hpp): elsewhere (GB10 / DGX Spark, arm64) --exact off runs none; only an
// explicit TQFN_CPU_MISS asks for it there, and the pool then refuses to start (11-18: --exact off on a GB10 failed every
// request with "TQFN_CPU_MISS needs an x86 CPU with AVX2")
#if defined(__x86_64__)
constexpr bool kCpuMissPoolBuilt = true;
#else
constexpr bool kCpuMissPoolBuilt = false;
#endif
// Experts read from the GGUF on demand (a host tier is their source, 31 GB .77): no pool unless asked. Its jobs would read
// the experts' GGUF mapping (there is no pinned packed copy), a SATA drive read of ~5 ms per expert on the host thread
// where a tier copy is ~0.2 ms; the same misses go through the tier instead.
// One sequence on a card that is not small (the 24 GB class, `big_one_sequence`): no pool unless asked. On .77 (3090, PCIe 3)
// skip 8 with the pool ran 75-118 tok/s, without it 77-119 (11-20, 2 rounds each), and on .188 the pool beside the copy
// engine's DMA is the platform fault's trigger (20261120_skip3). Small cards keep it (their CPU-owned experts, F26).
// Whether CpuMissPool can compute an expert projection of GGUF tensor type `type`: supports all non-trellis GGUF
// formats plus GGML_TQT (306), excluding trellis formats without a fast CPU decoder (TQT2=307, TQT3=308, FNT=330..341).
inline bool cpu_miss_supports_type(int type) {
    if (type < 0) return false;
    if (type == 307 || type == 308) return false;        // GGML_TQT2, GGML_TQT3
    if (type >= 330 && type <= 341) return false;        // GGML_FNT4..7, FNT4G512..7G512, FNT4X..7X
    if (type >= 350 && type <= 360) return false;        // GGML_FITQ_*
    return true;
}
// MTP expert slots on a small card: 64 on sm_80+; below sm_80 every expert of a <= 256-expert quantised trunk
// (BF16 30 / F16 1 / Q8_0 8 trunks: 144), 64 above 256 experts.
inline int small_card_mtp_slots(bool mma, int experts, int trunk_type) {
    if (mma || experts > 256) return 64;
    return (trunk_type == 30 || trunk_type == 1 || trunk_type == 8) ? std::min(experts, 144) : experts;
}
// Resident Q8_0 (I8H) gate+up/split projection kernel: the mma kernel where the caller picked it, the Volta kernel
// below sm_80 across all batch widths (on sm_80+ small matrices it misroutes UD-IQ4_XS), else the fast split-K matvec.
enum class I8hKernel { Mma, Volta, Fast };
inline I8hKernel i8h_kernel(bool use_mma, bool has_mma, int tokens, int cols) {
    if (use_mma) return I8hKernel::Mma;
    if (!has_mma && tokens >= 1 && cols % 32 == 0) return I8hKernel::Volta;
    return I8hKernel::Fast;
}
// Whether CpuMissPool auto-enables on small cards when TQFN_CPU_MISS is unset (env < 0) and --exact off.
// GGML_TQT (306) is supported when explicitly requested via TQFN_CPU_MISS=N (for slow-PCIe or low-VRAM hosts),
// but stays opt-in so 16 GB PCIe Gen4/5 GPUs keep adaptive 5 drafts and GPU DMA (~182 vs 116 tok/s on RTX 5060 Ti).
inline bool cpu_miss_auto_type(int type, bool mma = true) {
    return cpu_miss_supports_type(type) && type != 306 && (mma || (type != 8 && type != 20 && type != 23));
}
inline int cpu_miss_threads(int env_threads, bool exact, int cores, bool small_card_parallel = false, bool pool_built = kCpuMissPoolBuilt,
                            bool host_tier = false, bool big_one_sequence = false, bool trunk_cpu_fmt = true, bool trunk_cpu_auto = true) {
    if (!trunk_cpu_fmt) return 0;
    if (env_threads >= 0) return env_threads;
    if (!trunk_cpu_auto || small_card_parallel || !pool_built || host_tier || big_one_sequence) return 0;
    return exact ? 0 : std::max(1, std::min(15, cores / 2 - 1));
}
inline DraftPlan sequence_drafts(int manifest_drafts, bool exact, int env_threads, int cores, bool every_expert_resident, bool small_card, bool host_tier, bool trunk_cpu_fmt, bool trunk_cpu_auto) {
    // the 4-row block is the measured rule for one sequence's pool on any card (a 12 GB 3090: 5 drafts 44.8 / 44.6 tok/s,
    // 3 drafts 49-50); the layer call keeps its own budget (kCpuPoolMaxRows on a discrete card)
    const int threads = cpu_miss_threads(env_threads, exact, cores, false, kCpuMissPoolBuilt, host_tier, !small_card, trunk_cpu_fmt, trunk_cpu_auto);
    return one_sequence_drafts(manifest_drafts, cpu_pool_rows(threads, small_card), every_expert_resident);
}
// the pool reads missed experts from the pinned packed copy whenever it runs (11-06: the 3090 np 8 --exact off rows fell from
// 76 / 77 to 68 / 70 tok/s when the pool came from --exact off alone and read the GGUF mapping instead)
inline bool cpu_pool_reads_packed(int env_threads, bool exact, int cores, bool small_card_parallel = false, bool host_tier = false,
                                  bool big_one_sequence = false, bool trunk_cpu_fmt = true, bool trunk_cpu_auto = true) {
    return cpu_miss_threads(env_threads, exact, cores, small_card_parallel, kCpuMissPoolBuilt, host_tier, big_one_sequence, trunk_cpu_fmt, trunk_cpu_auto) > 0;
}
// Per-layer expert-slot profiles for Flash-Next (48 x 512) and Qwen4-35B-A3B (40 x 256), relative: scale_layer_slots fits
// them to the card's slot budget. Used when a manifest gives no layer_slots (48 x 512: Unsloth UD-IQ3_XXS on a 3090
// 130.6 / 85.4 -> 143.3 / 92.4 tok/s; 40 x 256: 8-domain held-out decode LRU trace cuts PCIe misses by 8-18 % across
// 96..192 slots/layer): the routing entropy profile belongs to the model, not to the file.
inline const char * flashnext_layer_profile(int layers, int experts) {
    if (layers == 48 && experts == 512)
        return "314,291,269,160,189,219,248,239,208,135,212,160,227,227,172,128,128,145,227,169,164,197,236,141,152,134,182,137,189,167,167,128,128,135,213,143,153,170,226,128,129,140,161,131,140,140,176,165";
    if (layers == 40 && (experts == 256 || experts == 128))
        return "203,174,182,135,155,154,118,122,143,141,121,128,143,155,198,110,115,140,185,87,96,135,162,157,94,126,162,120,128,138,136,122,129,148,159,162,172,159,176,201";
    return "";
}
constexpr int kCpuMissBudget = 4;
// The next layer call's CPU budget from whether the GPU was still busy (its hits and the miss copies) when the pool
// finished: the CPU is worth its misses while it finishes inside the GPU's own work for the call. One expert more after a
// call the CPU finished first, one less after a call the GPU had to wait for; 0 sends every miss over PCIe until a probe
// call (every probe_every calls) tries one expert again. The 11-03 rule compared the pool's finish with the host's time
// to queue the GPU work (microseconds), so the share collapsed: 3090 np 8 --exact off 1.8 experts per call, 65-71 tok/s;
// this rule 7.5 experts per call, PCIe -31 %, 76-78 tok/s (Strata 0.2.11: 71-74).
inline int next_cpu_budget(int budget, bool gpu_still_busy, int calls_at_zero, int max_budget = kCpuMissBudget,
                           int probe_every = 64) {
    if (budget <= 0) return calls_at_zero >= probe_every ? 1 : 0;
    if (!gpu_still_busy) return budget - 1;
    return std::min(max_budget, budget + 1);
}
// Staging slices (experts per double-buffered half) for one request on a small card: 64 instead of 128 for a prompt the
// engine's own chunk already covers. The smaller slices are 325 MB less plan room, and on a one-chunk prompt that room goes
// to expert banks that then stay resident (fewer experts streamed: 1.2K TTFT 2.22 -> 1.91 s, 8.5K 4.37 -> 4.29 s). A
// prompt longer than the engine chunk keeps the 128-expert slices: its plan is the measured one, and a smaller plan there
// lets a bigger QSA block fit, which changes the tokens (the prefill's chunk and block size are not text invariant).
inline int small_card_stage(bool small_card, bool stage_set, int stage, int prompt_tokens, int engine_chunk, int cap = 64) {
    if (!small_card || stage_set) return stage;
    return prompt_tokens <= engine_chunk ? std::min(stage, cap) : std::min(stage, 128);
}
// Positions per MTP catch-up piece (one-chunk prompts): the MTP layer's bank holds 64 of 512 experts, so a piece streams the
// MTP experts it routes to that the bank does not hold (one 1.9 MB expert each), and every piece routes to nearly all of
// them: the traffic is the MTP expert set once per piece. 1024-position pieces stream it 25 times for a 25K prompt (1.5 s of
// its TTFT), 4096-position pieces 7 times; the piece's buffers (mtp_prefill's concatenated rows, ~82 KB a position) set the
// ceiling. The MTP's routing shapes the drafts only, never the emitted tokens (verify is exact), so this is a speed knob.
inline int mtp_piece_tokens(int tokens, int cap = 4096) { return std::max(1, std::min(tokens, cap)); }
// Parking the LM heads (pinning a 634 MB copy, ~0.9 s with cudaMallocHost, and the unpark another ~0.2 s) for a prompt longer
// than the engine chunk is a probe: the room it frees can turn the prompt into one chunk and halve the expert bytes. Worth
// it only when that room can actually reach the one-chunk plan: at 16 GB a 25.3K prompt that needs 12.4 GB with 11.1 GB
// free paid 1.1 s of TTFT for a probe that could not succeed (11-12). plan_need = the one-chunk plan's need, room = what
// the plan sees free, heads = the bytes parking hands back, cached = what a trim of the async pool would add.
inline bool park_heads_for_one_chunk(size_t plan_need, size_t room, size_t heads, size_t cached) {
    if (!heads || !plan_need) return true;  // nothing known (a non-resident or composite head): keep the probe
    return plan_need <= room + heads + cached;
}

// The experts a layer's bank is built with: the most routed first (ties by id), at most cap, owned experts left out when
// a CPU pool computes them.
inline std::vector<int> bank_experts(const std::vector<int> & routed_count, int layer, size_t cap, bool cpu_pool) {
    std::vector<int> top;
    for (int e = 0; e < int(routed_count.size()); ++e) if (routed_count[size_t(e)] && !(cpu_pool && cpu_owned(layer, e))) top.push_back(e);
    std::stable_sort(top.begin(), top.end(), [&](int a, int b) { return routed_count[size_t(a)] > routed_count[size_t(b)]; });
    if (top.size() > cap) top.resize(cap);
    return top;
}
inline std::vector<int> bank_experts_tail(const std::vector<int> & tail_count, const std::vector<int> & total_count,
                                          int layer, size_t cap, bool cpu_pool) {
    std::vector<int> top;
    for (int e = 0; e < int(total_count.size()); ++e) {
        const int tc = e < int(tail_count.size()) ? tail_count[size_t(e)] : 0;
        if ((tc > 0 || total_count[size_t(e)] > 0) && !(cpu_pool && cpu_owned(layer, e))) top.push_back(e);
    }
    std::stable_sort(top.begin(), top.end(), [&](int a, int b) {
        const int ta = a < int(tail_count.size()) ? tail_count[size_t(a)] : 0;
        const int tb = b < int(tail_count.size()) ? tail_count[size_t(b)] : 0;
        if (ta != tb) return ta > tb;
        return total_count[size_t(a)] > total_count[size_t(b)];
    });
    if (top.size() > cap) top.resize(cap);
    return top;
}
inline std::vector<int> merge_tail_refill_experts(const std::vector<int> & tail_experts,
                                                  const std::vector<int> & prev_held, size_t cap) {
    std::vector<int> out;
    out.reserve(std::min(cap, tail_experts.size() + prev_held.size()));
    auto append_unique = [&](const std::vector<int> & src) {
        for (int e : src) {
            if (out.size() >= cap) break;
            if (std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
        }
    };
    append_unique(tail_experts);
    append_unique(prev_held);
    return out;
}

// Layer-major prefill: the routed experts a layer computes from its bank, in passes the bank holds. One pass when it holds
// them all (with a pack file only resident experts go through the bank); experts read from the GGUF on demand (no pack: a
// 31 GB RAM box) send every routed expert through it, more than it holds for any chunk of 256+ tokens (.77 rc170d: "mixed
// cache: active set exceeds slots" on every such prompt): resident ones first (no load), then cap at a time.
template <class Resident> inline std::vector<std::vector<int>> bank_passes(const std::vector<int> & experts, size_t cap, Resident resident) {
    if (experts.size() <= cap || cap == 0) return {experts};
    std::vector<int> order(experts);
    std::stable_partition(order.begin(), order.end(), [&](int e) { return bool(resident(e)); });
    std::vector<std::vector<int>> passes;
    for (size_t i = 0; i < order.size(); i += cap) passes.emplace_back(order.begin() + long(i), order.begin() + long(std::min(order.size(), i + cap)));
    return passes;
}

// Packed experts (one contiguous block per expert in the decode cache's row layout, so a cache miss is one copy): read
// from the manifest's experts file when it names one; otherwise built in pinned memory from the GGUF at start-up on a
// discrete GPU, so the released GGUF is the only expert source to download. A GPU that shares system memory (GB10)
// keeps every expert resident and needs no pack.
// Build the packed experts in pinned memory only on a discrete GPU without a pack file, outside hot/cold (its tiers manage
// expert memory) and when the pack fits in 60 % of the machine's RAM; otherwise the cache reads experts from the GGUF on
// demand. Hot/cold on .231 (23 GiB RAM) died pinning 51 GB.
// Also when the RAM available now (cgroup-aware) holds the pack beside `beside` (a full prompt's host buffers, the MTP pack
// and kHostTierReserve, what the host tier keeps free too): .188 in a 64 GB scope refused its 51 GB pack (60 % = 38 GB),
// took the host tier, pinned 50.9 GB there anyway and ran 0.78-0.85x of the pack (B4 / B5 vs F, exact, same hashes).
inline bool build_pack_in_memory(bool has_pack_file, bool integrated_gpu, bool hot_cold, double pack_bytes, double host_ram_bytes,
                                 double available_bytes = 0, double beside_bytes = 0) {
    if (has_pack_file || integrated_gpu || hot_cold) return false;
    if (available_bytes > 0) return pack_bytes + beside_bytes <= available_bytes;
    return pack_bytes <= 0.6 * host_ram_bytes;
}
inline bool qsa_host_raw_fits(size_t need_bytes, size_t available_bytes, size_t min_keep_bytes = size_t(2) << 30) {
    if (!available_bytes || !need_bytes) return true;
    return need_bytes <= available_bytes && available_bytes - need_bytes >= min_keep_bytes;
}
// Experts read from the GGUF on demand (a box whose RAM cannot pin the pack, .77: 31 GB): a pinned host tier of expert
// blocks under the GPU banks (host_expert_tier.hpp). Its blocks: what the box has available now, less a full-context
// prompt's host buffers (`prompt_host`: residual rows, embeddings, the K/V tail), the prefill stream ring and `reserve` for
// the box and the page cache the per-token reads need (embedding rows, dense weights); at most the experts the banks do
// not hold; none when fewer than `min_blocks` fit (a tier smaller than one layer call's misses only adds copies).
// Layer-outer prefill (experts read from the GGUF on demand: every layer over all chunks, so a layer's streamed experts
// are read once per prompt): how many leading chunks [b, e) run that way. Every chunk up to the prompt-cache snapshot
// boundary (the snapshot is taken once they are done; the tail after it runs as before), each of 256+ tokens (shorter
// chunks are not layer-major); 0 unless at least two (one chunk is layer-major already).
inline int layer_outer_chunks(const std::vector<std::pair<int, int>> & spans, int snap) {
    int n = 0;
    for (const auto & [b, e] : spans) {
        if (e - b < 256 || (snap > 0 && e > snap)) break;
        ++n;
    }
    return n >= 2 ? n : 0;
}
constexpr uint64_t kHostTierReserve = uint64_t(5) << 30;
// The host tier is filled at start (host_expert_tier.hpp warm_tier) only when it holds nearly every expert: then the fill
// is the working set (.188 in 64 GB: 24,569 of 24,576, first prompts 24-60 -> 97-112 tok/s). A tier of a third of them
// (.77, 31 GB) would read ~17 GB of experts picked by id from a SATA drive at start and keep few of the ones prompts route to.
inline bool warm_host_tier(uint64_t tier_blocks, uint64_t experts_total) { return tier_blocks * 10 >= experts_total * 9; }
// The tier's elastic chunks (host_expert_tier.hpp attach / detach): what RAM a prompt of several chunks needs beside the base
// tier (its host buffers: rows, a K/V tail past kv_keep positions; sized like the base tier, with kHostTierReserve) is held
// by experts while it is not needed, with kHostTierDecodeReserve left available in decode and for one-chunk prompts (31 GB
// .77, F4: the 3.8 GB of a 128K prompt's buffers and 2 GB of the reserve were free in every short row and at 32K; replay of
// the .77 routing, 8441 -> 11000 tier blocks: drive reads per step btree 25 -> 15, chat 14-16 -> 9-11, 32K 45 -> 26).
constexpr uint64_t kHostTierDecodeReserve = uint64_t(3) << 30;
constexpr uint64_t kHostTierChunk = uint64_t(512) << 20;
inline uint64_t prompt_host_bytes(uint64_t tokens, uint64_t rows_per_token, uint64_t kv_per_token, uint64_t kv_keep) {
    return tokens * rows_per_token + (kv_keep && tokens > kv_keep ? (tokens - kv_keep) * kv_per_token : 0);
}
inline int host_tier_chunks(uint64_t full_prompt_host) {
    return int((full_prompt_host + kHostTierReserve - kHostTierDecodeReserve) / kHostTierChunk);
}
// RAM the elastic chunks leave available for what comes next
inline uint64_t host_tier_keep(bool multi_chunk_prompt, uint64_t prompt_host) {
    return multi_chunk_prompt ? prompt_host + kHostTierReserve : kHostTierDecodeReserve;
}
inline int host_tier_blocks(uint64_t available, uint64_t prompt_host, uint64_t ring, uint64_t reserve, uint64_t block,
                            uint64_t off_card_experts, int min_blocks) {
    if (!block) return 0;
    const uint64_t taken = prompt_host + ring + reserve;
    const uint64_t n = std::min<uint64_t>(available > taken ? (available - taken) / block : 0, off_card_experts);
    return n < uint64_t(std::max(0, min_blocks)) ? 0 : int(std::min<uint64_t>(n, uint64_t(1) << 30));
}
// --split layer, discrete card: the most expert-pack bytes a rank may take so its box keeps `reserve` available. From what
// is available (per rank on the box) come the reserve, the head's prompt buffers (the last rank with one sequence, every rank
// with several: the residual rows and embeddings of a full-context prompt for the MTP catch-up) and, per pack byte, the pack
// itself (x1.02) and the host K/V tail of the same layers (`kv_per_pack`: tail bytes per pack byte); never above the pinned
// pack rule (0.6 x RAM). 2x 3090 at 128K: .77 (31 GB) took 16 layers by the pack rule alone and fell to 1.95 GB available.
inline uint64_t split_ram_cap(uint64_t available, uint64_t host_ram, uint64_t reserve, uint64_t head_bytes, double kv_per_pack,
                              uint64_t fixed_bytes = 0) {
    const uint64_t pinned_rule = uint64_t(0.6 * double(host_ram) / 1.02);
    const uint64_t taken = reserve + head_bytes + fixed_bytes;
    const uint64_t room = available > taken ? available - taken : 0;
    return std::min(pinned_rule, uint64_t(double(room) / (1.02 + std::max(0.0, kv_per_pack))));
}
constexpr uint64_t kSplitHostReserve = uint64_t(20) << 30;  // the 20 GB a box keeps for its own services
// a rank's host memory besides its experts, K/V tail and prompt buffers: CUDA / NCCL host buffers and pinned staging (2x 3090
// 11-19: .77 holding one layer at 128K used 13.4 GB, 5.3 GB of it neither pack nor prompt buffers, 1.5 of that the MTP pack)
constexpr uint64_t kSplitHostFixed = uint64_t(4) << 30;
// The load's 512-token warm-up chunk runs where this rank's first layer reads packed experts. --split layer: only when every
// rank's does (a rank on a box whose RAM cannot pin its layers reads the GGUF on demand; 2x 3090 .188 + .77 11-19: rank 0
// ran the chunk, rank 1 did not, "the ranks diverged" at load). `packed_on_rank`: each rank's answer
inline bool warm_prefill_chunk(const std::vector<int> & packed_on_rank) {
    for (int p : packed_on_rank) if (!p) return false;
    return !packed_on_rank.empty();
}
// Pages that may be dropped once the experts sit in pinned memory: the trunk expert tensors only. The per-layer token
// embedding (Flash-Next: 28.8 GB, one 90-byte row per token and layer) is read from the file at every token; with its
// pages dropped each new token waited on the disk (3090: chats 79-88 instead of 94-103 tok/s, 32K first token +2.7 s).
inline bool drop_after_pack(const std::string & tensor) {
    const auto exps = tensor.find("_exps.weight");
    return tensor.rfind("blk.", 0) == 0 && exps != std::string::npos && exps + 12 == tensor.size();
}
inline bool drop_layer_after_pack(const std::string & tensor, int layer) {
    return tensor.rfind("blk." + std::to_string(layer) + ".", 0) == 0 && drop_after_pack(tensor);
}
// Read at start-up so the first requests do not fault it in from the disk, when it fits half the RAM: on a small host
// (.231: 23 GiB, 28.8 GB embedding) the read only cycles the page cache and evicts the cold experts.
// `available`: the RAM still available after the pinned pack (cgroup-aware; 0: not known): the table must stay cached
// beside it with 2 GB to spare (.188 in a 64 GB scope: 28.8 GB read at start beside a 51 GB pinned pack, about half of
// it cached afterwards: 12 major faults per decoded token, 0.86-0.93x of the same build with all RAM)
inline bool warm_at_start(const std::string & tensor, double tensor_bytes, double host_ram_bytes, double available = 0) {
    return tensor == "per_layer_token_embd.weight" && tensor_bytes <= 0.5 * host_ram_bytes &&
           (available <= 0 || tensor_bytes + 2e9 <= available);
}
// The per-layer token embedding when it is not read at start (larger than half the RAM): its rows are read one by one
// (90 bytes per token and layer), so a fault must not pull the default 128 KB of read-ahead with it (.77, SATA: a 16K
// chunk's 262K rows read ~33 GB around them, 20 s per chunk beside the expert reads; decode 48 faults per token)
// The same rows are asked for together (MADV_WILLNEED per row, MappedGguf::gather_rows), so a step's misses are read in
// parallel instead of one fault after another.
inline bool read_rows_randomly(const std::string & tensor, double tensor_bytes, double host_ram_bytes, double available = 0) {
    return tensor == "per_layer_token_embd.weight" && !warm_at_start(tensor, tensor_bytes, host_ram_bytes, available);
}
// Prefill chunk: the engine's --prefill-chunk setting (default 16384), whether or not the manifest names one; the
// manifest value counts only when that setting is off. A manifest without chunk= once prefilled in chunks of 8 (32K: 263 s).
inline int prefill_chunk(int tune_chunk, int manifest_chunk) { return tune_chunk > 0 ? tune_chunk : manifest_chunk; }
// A small card's prefill chunk (every chunk streams every expert once, so the plan takes the largest that fits): the
// prompt's own length, rounded up to 1 KiB, never above max_chunk. A prompt shorter than the engine's chunk gets its own
// length: the experts stream either way, and the 16K chunk's activation and staging buffers (6.5 GB at 1.2K tokens) are
// only taken from the expert banks, which then have to be refilled after the prompt (11-11: 1.2K TTFT 2.41 -> 2.20 s).
inline int small_card_chunk(int prompt_tokens, int max_chunk) {
    if (prompt_tokens <= 0) return 0;
    const int up = (prompt_tokens + 1023) / 1024 * 1024;
    return std::min(max_chunk, std::max(up, 1024));
}
// When every expert already fits in VRAM on a 16 GB card (e.g. REAP-128E: 128/128 slots), no non-resident experts
// stream per chunk, so multi-chunk prompts keep the engine's 16K chunk cap instead of inflating to 32K (which evicted
// banks) and borrow only the shortfall instead of releasing all 40 banks.
inline int small_card_max_chunk(bool all_experts_resident, int engine_chunk, int max_chunk = 32768) {
    return all_experts_resident && engine_chunk > 0 ? std::min(engine_chunk, max_chunk) : max_chunk;
}
// A small card's prompt chunk: --prefill-chunk caps the prompt's own length, never sizes a short prompt (#232: 12288 made
// a 257-token prompt one 12288 chunk -> "active set exceeds slots"). A card that is not small takes the setting.
inline int small_card_prompt_chunk(int prompt_tokens, bool small_card, bool chunk_set, int engine_chunk, int sc_max_chunk) {
    if (!small_card) return engine_chunk;
    return small_card_chunk(prompt_tokens, chunk_set ? std::min(engine_chunk, sc_max_chunk) : sc_max_chunk);
}
inline bool small_card_borrows_all_banks(bool small_card, bool all_experts_resident, int tokens, int chunk, bool auto_borrow) {
    return small_card && !all_experts_resident && tokens > chunk && auto_borrow;
}
// A 24 GB card's prefill chunk for a prompt shorter than the engine chunk: the prompt's length rounded up to 1 KiB (at
// least min_chunk, prefill_choice's floor), so its plan sizes the scratch arena for the prompt and not for a 16K chunk.
// The prompt is one chunk either way (same chunk boundaries, same selection block), so the text does not change; the plan
// borrows fewer expert banks (3090, 59 GiB host, IQ3_XXS file: a 300-token prompt released 19 banks / 6.5 GB and refilled
// them in 350 ms every request). Prompts longer than the engine chunk keep it.
inline int short_prompt_chunk(int prompt_tokens, int engine_chunk, int min_chunk = 2048) {
    if (prompt_tokens <= 0 || prompt_tokens > engine_chunk) return engine_chunk;
    return std::min(engine_chunk, std::max(min_chunk, (prompt_tokens + 1023) / 1024 * 1024));
}
// Byte cap of the expert banks. slots=auto sizes the banks from free device memory itself, so its cap is the device; a
// fixed budget_gb (taken from one card) capped a GB10's 512 resident slots at 18 GB and evicted layers mid-prompt.
inline size_t bank_budget_bytes(bool slots_auto, double budget_gb, size_t device_total) {
    return slots_auto ? device_total : size_t(budget_gb * 1024.0 * 1024.0 * 1024.0);
}
// Per-layer expert slots from a plan (counts per layer, any scale): scaled to slots x layers, each in [1, experts].
// When every expert fits (slots >= experts, e.g. a GB10) the plan is a cache plan for smaller cards: every layer keeps all.
// A layer the scale would put above `experts` keeps all its experts and the rest of the budget goes to the other layers
// (water-filling): clamping alone threw those slots away (2x RTX 4090 --split layer, 11-14: 5 layers at 512, rank 0 over
// its budget and rank 1 ~1,150 slot-layers = 2.3 GB of VRAM idle).
inline std::vector<int> scale_layer_slots(std::vector<int> caps, int slots, int experts) {
    if (slots >= experts) return std::vector<int>(caps.size(), experts);
    long total = 0; for (int c : caps) total += c;
    long want = long(slots) * long(caps.size());
    if (total == want || total <= 0) return caps;
    const std::vector<int> plan = caps;
    std::vector<char> full(caps.size(), 0);
    for (bool clamped = true; clamped;) {
        clamped = false; long t = 0;
        for (size_t i = 0; i < plan.size(); ++i) if (!full[i]) t += plan[i];
        if (t <= 0) break;
        for (size_t i = 0; i < plan.size(); ++i)
            if (!full[i] && double(plan[i]) * double(want) / double(t) >= double(experts)) {
                full[i] = 1; caps[i] = experts; want -= experts; clamped = true;
            }
        if (!clamped)
            for (size_t i = 0; i < plan.size(); ++i)
                if (!full[i]) caps[i] = std::max(1, std::min(experts, int(double(plan[i]) * double(want) / double(t) + 0.5)));
    }
    return caps;
}
// The same over the layers this process holds banks for (`owned`; --split layer: this rank's trunk layers): the budget is
// slots x owned layers, spread by the plan's shape over those layers only. Layers not owned keep `slots` (no bank there).
inline std::vector<int> scale_owned_layer_slots(const std::vector<int> & caps, const std::vector<bool> & owned, int slots,
                                                int experts, int min_slots = 0) {
    if (owned.size() != caps.size()) return lift_layer_floor(scale_layer_slots(caps, slots, experts), min_slots, experts);
    std::vector<int> mine;
    for (size_t i = 0; i < caps.size(); ++i) if (owned[i]) mine.push_back(caps[i]);
    if (mine.empty()) return caps;
    mine = lift_layer_floor(scale_layer_slots(mine, slots, experts), min_slots, experts);
    std::vector<int> out(caps.size(), std::min(slots, experts));
    for (size_t i = 0, j = 0; i < caps.size(); ++i) if (owned[i]) out[i] = mine[j++];
    return out;
}

// Image prompts (Qwen3-VL M-RoPE, as llama.cpp mtmd and the model's own processor place them): an image of nx x ny merged
// patches whose first placeholder sits at RoPE position p gives its placeholder r the positions (t, h, w) = (p, p + r / nx,
// p + r % nx), and the token after it RoPE position p + max(nx, ny). A text token has t = h = w. Returns [P][3] (t, h, w)
// per prompt position, images in prompt order; *end: the RoPE position after the prompt (a later token at K/V position c
// sits at c - (P - *end)).
struct ImageRows { int at = 0, n = 0; size_t row0 = 0; };
inline const float * image_embedding_at(const std::vector<ImageRows> & spans, const std::vector<float> & emb,
                                        size_t width, int position) {
    if (emb.empty()) return nullptr;
    for (const auto & span : spans) {
        if (position >= span.at && position - span.at < span.n)
            return emb.data() + (span.row0 + size_t(position - span.at)) * width;
    }
    return nullptr;
}
inline void replace_image_embedding_rows(std::vector<float> & rows, const std::vector<ImageRows> & spans,
                                         const std::vector<float> & projected, size_t width, int first_token) {
    if (projected.empty()) return;
    const int64_t end_token = int64_t(first_token) + int64_t(rows.size() / width);
    for (const auto & span : spans) {
        const int64_t begin = std::max<int64_t>(first_token, span.at);
        const int64_t end = std::min(end_token, int64_t(span.at) + span.n);
        if (begin >= end) continue;
        std::copy_n(projected.data() + (span.row0 + size_t(begin - span.at)) * width, size_t(end - begin) * width,
                    rows.data() + size_t(begin - first_token) * width);
    }
}
inline std::vector<int> image_rope_positions(int P, const std::vector<tqllm::ImageSpanKey> & images, int * end) {
    std::vector<int> pos(size_t(std::max(P, 0)) * 3);
    int p = 0; size_t k = 0;
    for (int i = 0; i < P;) {
        if (k < images.size() && uint32_t(i) == images[k].at) {
            const auto & im = images[k++];
            if (im.nx <= 0 || im.ny <= 0 || int64_t(i) + int64_t(im.nx) * im.ny > P) throw std::invalid_argument("image placeholders run past the prompt");
            const int nt = im.nx * im.ny;
            for (int r = 0; r < nt; ++r) { int * e = pos.data() + 3 * size_t(i + r); e[0] = p; e[1] = p + r / im.nx; e[2] = p + r % im.nx; }
            i += nt; p += std::max(im.nx, im.ny);
        } else {
            int * e = pos.data() + 3 * size_t(i); e[0] = e[1] = e[2] = p; ++i; ++p;
        }
    }
    if (k != images.size()) throw std::invalid_argument("image placeholders out of order or beyond the prompt");
    if (end) *end = p;
    return pos;
}


// Expert banks (and the pinned pack they fill from) take the 16-row tiled layout only where the grouped kernels that read it
// exist (sm_80+). Volta's expert kernels read plain rows: with tiled banks a V100 computed every routed expert of a prompt
// from shuffled bytes (Qwen4-35B-A3B UD-IQ4_XS garbage, 2.0.0 - 2.1.0). Trellis files (TQ_XS) have no tiled form, so they ran.
inline bool tile_expert_banks(bool mma_m16n8) { return mma_m16n8; }
// Auto KV for one long sequence on a discrete card: the most exact format whose context state fits on the device beside
// every expert bank. When none fits, BF16 with the K/V in host memory (2.1.2): a lossy device K/V that still borrows expert
// banks halved decode after a 105K prompt on a 3090 (UD-IQ4_XS, qsa-q8q4: 196 -> 97 tok/s) and changed the output.
enum class AutoKv { Bf16, Q8, Q8Q4, Bf16Host, Q8Borrow };  // Q8Borrow: device qsa-q8, long prompts borrow banks
inline AutoKv pick_auto_kv(size_t headroom, size_t need_bf16, size_t need_q8, size_t need_q8q4) {
    if (need_bf16 <= headroom) return AutoKv::Bf16;
    if (need_q8 <= headroom) return AutoKv::Q8;
    if (need_q8q4 <= headroom) return AutoKv::Q8Q4;
    return AutoKv::Bf16Host;
}
// On 16 GB cards where all experts fit (e.g. REAP-128E: ~5.9 GiB banks) and context >= 256K, full-context K/V overflows
// device VRAM onto host VMM pages: qsa-q8q4 + host_kv keeps all 128/128 banks resident while cutting 1M host-K/V RAM and
// PCIe gather traffic by 2.46x (8.1 GiB vs 20.0 GiB BF16).
// A discrete card that holds every bank plus the working room (decode reserve + MTP bank) but not a full context beside
// them (a 3090 that also drives the display: ~1.5 GB less free): device qsa-q8 whose long prompts borrow banks beats
// BF16 host K/V, whose host gather keeps decode graphs from capturing (.188 3090, UD-IQ4_XS + DFlash2, 140K context,
// ad3767b30, 12-16: coding 334 -> 626 tok/s; 100K prompt 121 -> 187; short after it 108 -> 173; passkeys 3/3 both).
// --exact off never falls back to BF16 host K/V: short of memory, the smaller format is the right trade (BF16 is twice
// q8's host RAM and PCIe gather); only --exact on, where a lossy KV is a conflict, keeps BF16 host K/V.
inline AutoKv pick_auto_kv_long(size_t headroom, size_t need_bf16, size_t need_q8, size_t need_q8q4,
                                bool small_card, int context, bool all_experts_fit, bool banks_fit_working = false,
                                bool exact = false, size_t host_cut = ~size_t(0)) {
    const AutoKv base = pick_auto_kv(headroom, need_bf16, need_q8, need_q8q4);
    // a q8 / q8q4 pick whose K/V would still live in host memory (need > host_cut) loses to device qsa-q8 with borrowed
    // banks the same way BF16 host does (.188 3090, 12-16: the display moved 150 MB, auto chose q8q4 + host K/V, 410 tok/s)
    const bool host_side = (base == AutoKv::Q8 && need_q8 > host_cut) || (base == AutoKv::Q8Q4 && need_q8q4 > host_cut);
    if (host_side && !exact && !small_card && banks_fit_working && context <= 262144) return AutoKv::Q8Borrow;
    if (base != AutoKv::Bf16Host) return base;
    if (small_card && all_experts_fit && context >= 262144) return AutoKv::Q8Q4;
    if (exact) return AutoKv::Bf16Host;
    if (!small_card && banks_fit_working && context <= 262144) return AutoKv::Q8Borrow;
    return AutoKv::Q8;  // q8 with its K/V in host memory (half BF16's)
}
// Map CLI / TQFN_KV names (including llama.cpp / --list-kv aliases) onto Flash-Next's QSA-capable KV formats.
inline std::string resolve_fn_kv_name(const char * raw) {
    if (!raw || !*raw) return "bf16";
    const std::string s(raw);
    if (s == "q8" || s == "q8/q8" || s == "q8_0" || s == "q8_0/q8_0") return "qsa-q8";
    if (s == "q8/q4" || s == "q8_0/q4_0") return "qsa-q8q4";
    if (s == "f16" || s == "bf16") return "bf16";
    return s;
}

// Expert kernel selection (ExpertFmtCaps, select_expert_path): expert_path_rules.hpp, included at the top.

// Per-arch defaults table across the tested targets (sm_70 / 86 / 89 / 120 / 121): centralizes the hardware knobs
// that previously lived in scattered cc / unified / small_card checks.
struct ArchSpec {
    int cc = 0;
    bool default_unified = false;
    bool tile_experts = false;
    bool layer_graphs_discrete = false;
    bool layer_graphs_unified = false;
    int gdn_vpw_discrete = 4;
    int gdn_vpw_multi_discrete = 8;
    int gdn_vpw_unified_small = 2;
    int gdn_vpw_unified_large = 4;
    int gdn_vpw_tree = 4;
};

inline constexpr ArchSpec kArchSpecs[] = {
    // cc   unif   tile   g_disc g_unif  vpw_d  vpwm_d vpw_us vpw_ul vpw_tree
    { 70,  false, false, true,  true,   2,     2,     2,     4,     2 },  // Volta V100
    { 86,  false, true,  true,  true,   2,     8,     2,     4,     4 },  // Ampere RTX 3090
    { 89,  false, true,  true,  true,   4,     8,     2,     4,     4 },  // Ada RTX 4090 / 4080
    { 120, false, true,  false, true,   4,     8,     2,     4,     4 },  // Blackwell discrete (RTX 5060 Ti / 5090)
    { 121, true,  true,  false, true,   4,     8,     2,     4,     4 },  // Blackwell GB10 (unified)
};

inline const ArchSpec * find_arch_spec(int cc) {
    for (const auto & row : kArchSpecs) if (row.cc == cc) return &row;
    return nullptr;
}

struct ArchDefaults {
    int cc = 0;
    bool unified_memory = false;
    bool mma_m16n8 = false;
    bool tile_experts = false;
    bool layer_graphs = false;
    bool next_layer_prefetch = true;
    int drafts = 5;
    int kv_host_keep = kKvHostKeepDefault;
    bool cpu_pool_auto = false;
    int cpu_pool_rows = kCpuPoolMaxRows;
    int gdn_vpw = 4;
    int gdn_vpw_multi = 8;
    int gdn_vpw_tree = 4;
};

// Volta (sm_70) small cards hold 78-186/256 experts in VRAM; next-layer guess copies thrash PCIe and LRU banks.
inline bool next_layer_prefetch(int cc, bool small_card) {
    return !((cc / 10 == 7) && small_card);
}

inline ArchDefaults arch_defaults(int cc, bool small_card, bool unified_memory, int rows = 1) {
    const ArchSpec * spec = find_arch_spec(cc);
    const bool mma = cc >= 80;
    const bool sm70 = (cc / 10) == 7;
    ArchDefaults d{};
    d.cc = cc;
    d.unified_memory = unified_memory;
    d.mma_m16n8 = mma;
    d.tile_experts = spec ? spec->tile_experts : tile_expert_banks(mma);
    d.layer_graphs = spec ? (unified_memory ? spec->layer_graphs_unified : spec->layer_graphs_discrete)
                          : layer_graphs(unified_memory, cc / 10);
    d.next_layer_prefetch = next_layer_prefetch(cc, small_card);
    d.kv_host_keep = default_kv_host_keep(small_card);
    d.cpu_pool_auto = small_card && !unified_memory;
    d.cpu_pool_rows = cpu_pool_rows(1, small_card);
    d.drafts = one_sequence_drafts(3, d.cpu_pool_auto ? d.cpu_pool_rows : 0, unified_memory).drafts;
    if (spec) {
        d.gdn_vpw = unified_memory ? (rows <= 4 ? spec->gdn_vpw_unified_small : spec->gdn_vpw_unified_large) : spec->gdn_vpw_discrete;
        d.gdn_vpw_multi = unified_memory ? (rows <= 4 ? spec->gdn_vpw_unified_small : spec->gdn_vpw_unified_large) : spec->gdn_vpw_multi_discrete;
        d.gdn_vpw_tree = (!unified_memory) ? spec->gdn_vpw_tree : 4;
    } else {
        d.gdn_vpw = (!unified_memory && sm70) ? 2 : !unified_memory ? 4 : (rows <= 4 ? 2 : 4);
        d.gdn_vpw_multi = (!unified_memory && sm70) ? 2 : !unified_memory ? 8 : (rows <= 4 ? 2 : 4);
        d.gdn_vpw_tree = (!unified_memory && sm70) ? 2 : 4;
    }
    return d;
}

inline int gdn_vpw(int cc, bool unified_memory, int rows, bool multi = false, bool tree = false) {
    const ArchDefaults d = arch_defaults(cc, false, unified_memory, rows);
    if (tree) return d.gdn_vpw_tree;
    return multi ? d.gdn_vpw_multi : d.gdn_vpw;
}

// Section 6: Draft window from live expert miss rate and drafter selection by residency.
// Longer draft chains touch more distinct spilling experts per step (PCIe copies), while resident VRAM costs 0 copies.
constexpr double kLiveDraftMissLow = 16.0;
constexpr double kLiveDraftMissHigh = 128.0;

inline int live_draft_window(int base_drafts, double misses_per_step, bool every_expert_resident, int min_drafts = 2) {
    if (base_drafts <= 0 || every_expert_resident) return base_drafts;
    const int floor_drafts = std::min(base_drafts, std::max(1, min_drafts));
    if (base_drafts <= floor_drafts || misses_per_step <= kLiveDraftMissLow) return base_drafts;
    if (misses_per_step >= kLiveDraftMissHigh) return floor_drafts;
    const double frac = (misses_per_step - kLiveDraftMissLow) / (kLiveDraftMissHigh - kLiveDraftMissLow);
    const int w = int(std::lround(double(base_drafts) - frac * double(base_drafts - floor_drafts)));
    return std::clamp(w, floor_drafts, base_drafts);
}

struct LiveDraftWindow {
    double ema_misses = 0.0;
    int steps = 0;

    void observe(uint64_t step_misses) {
        const double m = double(step_misses);
        ema_misses = steps++ ? 0.75 * ema_misses + 0.25 * m : m;
    }

    int window(int base_drafts, bool every_expert_resident, int min_drafts = 2) const {
        if (steps < 2 || every_expert_resident || base_drafts <= 0) return base_drafts;
        return live_draft_window(base_drafts, ema_misses, every_expert_resident, min_drafts);
    }
};

enum class DrafterChoice { None, Mtp, Dflash2 };

// DFlash2 holds ~720 MiB of device memory that goes to expert banks when experts spill; prefer DFlash2 when every
// expert fits on device, and prefer MTP when experts spill (unless only DFlash2 was provided).
inline DrafterChoice select_drafter_by_residency(bool dflash_available, bool mtp_available, bool every_expert_resident) {
    if (dflash_available && (every_expert_resident || !mtp_available)) return DrafterChoice::Dflash2;
    if (mtp_available) return DrafterChoice::Mtp;
    return DrafterChoice::None;
}

// Single-slot runs load DFlash2 when auto-slots or residency picks it; multi-slot batched DFlash2 (~1.3 GB for
// weights, K/V rings, and feature table) loads only when every expert fits on device (or on unified memory).
// small_volta: a small card without m16n8 MMA (V100 16 GB). Its DFlash2 weights cost expert slots (230 vs 247 of 256
// per layer) and greedy decode measured 80.5 tok/s with DFlash2 vs 115.4 MTP-only (12-16, 3.3 ad3767b30, 16K context):
// with an MTP head it drafts with MTP and leaves DFlash2 unloaded (owner 12-16: DFlash2 on the 3090, not on the V100).
inline bool should_load_dflash(int nslots, bool dflash_available, bool mtp_available,
                               bool every_expert_resident, bool slots_auto, bool unified_memory, bool small_volta = false) {
    if (!dflash_available) return false;
    if (small_volta && mtp_available) return false;
    if (nslots <= 1) {
        return slots_auto ||
               select_drafter_by_residency(true, mtp_available, every_expert_resident) == DrafterChoice::Dflash2;
    }
    return (every_expert_resident || unified_memory) &&
           select_drafter_by_residency(true, mtp_available, every_expert_resident) == DrafterChoice::Dflash2;
}
// MTP step graphs are local to the last rank under --split layer --np 1 (head_only), so only other split modes block them.
inline bool split_blocks_mtp_graph(bool split, bool head_only, bool last_rank) {
    return split && !(head_only && last_rank);
}
// Shared eligibility for 2-GPU --split layer --np 1 static per-rank full-step CUDA graphs and the matching eager
// trunk_layers() fast path (which skips split_check so graph-hit and eager-fallback ranks stay in exact NCCL lockstep).
inline bool split_full_step_graph_ok(bool spec, bool split, bool head_only, int world,
                                     bool rows_to_all, bool looped, bool has_cap) {
    return spec && split && head_only && world == 2 && !rows_to_all && !looped && !has_cap;
}
inline bool split_greedy_head_ok(bool split, bool head_only, int world) {
    return !split || (head_only && world == 2);
}
// Valid indices in an M-RoPE override table are [0, mrope_table_positions(kv_capacity) - 1].
// Graph capture prewarms RoPE up to graph_prepare_rope_last(pos, n, kv_capacity), which stays
// strictly below mrope_table_positions(kv_capacity) for every valid decode/verify step (pos + n <= kv_capacity).
inline int64_t mrope_table_positions(int kv_capacity) {
    return int64_t(kv_capacity) + 64;
}
inline int graph_prepare_rope_last(int pos, int n, int kv_capacity) {
    return std::max(pos + n + 63, kv_capacity + 63);
}
// Parse trunk layer index L from "blk.<L>..." for 0 <= L < layers, or -1 for non-trunk tensors (MTP, output.weight, etc.).
inline int trunk_layer_of(const std::string & name, int layers) {
    if (name.rfind("blk.", 0) != 0) return -1;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) return -1;
    int l = 0;
    for (size_t k = 4; k < dot; ++k) {
        if (name[k] < '0' || name[k] > '9') return -1;
        l = l * 10 + (name[k] - '0');
        if (l >= layers) return -1;
    }
    return l;
}
// MTP draft / catch-up step as one static graph (fn_mtp.cpp mtp_batch): rows after the prompt (catch-up rows and chained
// drafts), at most max_n rows, decode arena on, K/V on the device and room for the rows; a failed capture stays eager.
inline bool mtp_graph_ok(int n, int max_n, bool prompt_rows, bool arena, bool hot_map, bool split, bool device_embd,
                         bool kv_on_device, int len, int cap, bool failed) {
    return !prompt_rows && n >= 1 && n <= max_n && arena && !hot_map && !split && device_embd && kv_on_device &&
           len > 0 && len + n <= cap && !failed;
}
// a captured exec is kept only when nothing in the capture fell back to cudaMalloc (those buffers are freed after it)
inline bool capture_cacheable(size_t mallocs_before, size_t mallocs_after) { return mallocs_before == mallocs_after; }
// the attention position bucket of a static decode graph: 4 coarse buckets up to 262144, clamped to capacity
inline int decode_pos_bucket(int rows_end, int capacity, bool sparse) {
    if (capacity <= 0) return 0;
    static constexpr int kBuckets[] = {1024, 4096, 32768, 262144};
    int b = capacity;
    for (int cand : kBuckets) {
        if (rows_end <= cand) { b = std::min(cand, capacity); break; }
    }
    if (sparse) b = std::min(capacity, std::max(b, 32768));
    return b;
}
// bound static full-step/MTP graph handles on <= 24 GB cards or when free VRAM dips below 1.5 GiB (0 = unbounded)
inline size_t decode_graph_cache_cap(size_t total_vram_bytes, size_t free_vram_bytes) {
    constexpr size_t kTightTotal = size_t(25) << 30;
    constexpr size_t kLowFree = size_t(1536) << 20;
    if (free_vram_bytes > 0 && free_vram_bytes < kLowFree) return 12;
    if (total_vram_bytes > 0 && total_vram_bytes <= kTightTotal) return 16;
    return 0;
}
// a kept model's captured full-step / MTP graphs survive a new request only when every buffer they hold is where it was
// (same state signature), the expert banks and the decode arena are the same, and no M-RoPE table (an image prompt) was set
inline bool keep_request_graphs(uint64_t old_sig, uint64_t new_sig, int old_epoch, int new_epoch, const void * old_arena,
                                const void * new_arena, bool had_rope) {
    return !had_rope && old_sig == new_sig && old_epoch == new_epoch && old_arena == new_arena;
}
// kept MTP graphs share the new request's kv_epoch only if they were captured against the same banks and decode arena
inline bool keep_mtp_graphs(bool has_graphs, int mtp_epoch, int cur_epoch, const void * mtp_arena, const void * cur_arena) {
    return has_graphs && mtp_epoch == cur_epoch && mtp_arena == cur_arena;
}
// after a prompt's bank refill, the MTP bank is rebuilt whole when it exists but misses experts it was planned to hold
// (the catch-up built it in the prefill's tight memory) and the free memory holds it (need: its bytes plus a margin); a
// cache planned for fewer than every expert keeps its bank
inline bool rebuild_mtp_bank(bool bank_ready, bool full_bank, int cache_slots, int experts, size_t free_bytes, size_t need_bytes) {
    return bank_ready && !full_bank && cache_slots >= experts && free_bytes >= need_bytes;
}
// FITQ serving admission rules shared between the tqserve entry point and FlashNextEngine load.
struct FitqAdmission {
    bool has_mma = true;
    bool mixed_shards = false;
    bool split_experts = false;
    bool unsupported_split_world = false;
    bool multi_slot = false;
    bool external_draft = false;
    bool unsupported_manifest = false;
};
inline const char * fitq_admission_error(const FitqAdmission & a) {
    if (!a.has_mma) return "FITQ inference requires sm_80 or newer; use the TQ_XS GGUF";
    if (a.mixed_shards) return "FITQ cannot be mixed with GGUF shards";
    if (a.split_experts) return "FITQ does not support --split experts yet";
    if (a.unsupported_split_world) return "FITQ --split layer requires two GPUs (--tp-world 2)";
    if (a.multi_slot) return "FITQ requires one slot (--np 1)";
    if (a.external_draft) return "FITQ does not support external drafters or --self-spec yet";
    if (a.unsupported_manifest) return "FITQ does not support hot/cold expert manifests or loop adapters; serve the FITQ folder directly";
    return nullptr;
}
// presence_penalty window (FlashNextEngine::pick): is tok among the last lastn tokens in front of verify row `row`?
// Those tokens are the output tail `win` (the last min(lastn, output) tokens before row 0) followed by the drafts
// block[1..row] (block[0] is the last output token, already in win). A window shorter than the block keeps only the
// last lastn drafts. lastn == 0 is the whole-output window: every draft counts and the caller checks the output.
// block may be null when row == 0.
inline bool presence_window_has(const std::vector<int> & win, const int * block, int row, int lastn, int tok) {
    for (int j = lastn > 0 ? std::max(1, row - lastn + 1) : 1; j <= row; ++j) if (block[j] == tok) return true;
    if (lastn <= 0) return false;
    const int drop = std::min(int(win.size()), std::max(0, int(win.size()) + row - lastn));
    return std::find(win.begin() + drop, win.end(), tok) != win.end();
}
// Prefill QSA slice size through QsaGather when part of K/V lives on the host: 32..64 queries per gather so every slice
// stays on the Tensor-Core prefill kernel (nb >= 32) while shared QsaGather scratch stays <= 64 x 2051 rows (~105 MiB).
inline int qsa_host_gather_slice(int rem) {
    if (rem <= 64) return rem;
    return rem < 96 ? rem / 2 : 64;
}
// QSA selected attention on a VMM K/V buffer (TQFN_KV_HOST, pages may sit in host memory) reads per query, never the grouped
// kernel: the grouped one tiles a slice's union of picks, so a row's rounding followed the other queries of its slice, and
// with some pages on the host (free memory decides which) the slice's picks went through QsaGather renumbered in claim order.
// The same 10K-token prompt then gave other rows, drafts and text per request and per run (3090, --exact on).
inline bool kv_reads_per_query(bool vmm) { return vmm; }
// A finished request becomes copy history (copy drafts for the next requests) unless --exact on: drafts copied from an
// earlier request lay a verify block out differently, and the greedy token at a near tie can follow the layout (DFlash2,
// 10K-token prompt on a 3090: 3 requests, 3 texts), so the same request must not draft from what ran before it.
inline bool keep_copy_history(bool exact) { return !exact; }
// A prompt slice (32+ queries) reads its selection through QsaGather only when some cell it can reach is in host memory.
// Gathered, the grouped kernel tiles the slice's union of picks, so a row's rounding follows the other queries of its slice,
// and the slices follow the prefill plan, which follows free memory: the first request (one pass) and the next ones
// (chunked) gave other rows, other drafts, other text (10K-token prompt, 3090). In place, each query reads alone.
inline bool prefill_gathers(bool host_cell_in_reach) { return host_cell_in_reach; }
}  // namespace tqllm::flashnext
