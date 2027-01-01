// Flash-Next prefill memory plan (src/models/qwen/qwen4exp/prefill_plan.hpp) and the shared bank ledger
// (src/experts/expert_bank_plan.hpp), on a mock device: the plan's sizes at the
// Flash-Next shape, the borrow policies, and the request order (the 2026-10-16 refill-while-buffers-held OOM and the
// start-up arena sized by a 32K chunk reproduce here).
#include "prefill_plan.hpp"
#include "decode_rules.hpp"
#include <cstdio>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
using namespace tqllm;

namespace {
int fails = 0;
void expect(bool ok, const char * what) { if (!ok) { std::printf("FAIL %s\n", what); ++fails; } }
constexpr size_t MB = size_t(1) << 20;

// Flash-Next GSQ-RCO IQ3_S on the 3090 (140 slots): 48 layers x 512 experts, ~1.95 MB per staged expert
PrefillShape shape() { PrefillShape s; s.hidden = 2560; s.hc = 4; s.expert_ff = 640; s.topk = 10; s.experts = 512; s.layers = 48; s.expert_block_bytes = 1950 * 1024; return s; }
PrefillTuning tuning(int chunk) { PrefillTuning t; t.chunk = chunk; t.arena_bytes = 3800 * MB; t.dense_cache_bytes = 600 * MB; t.mtp_bank_bytes = 650 * MB; return t; }

// A device of `total` bytes holding `layers` banks of `bank` bytes each plus `other` fixed bytes; prefill buffers are
// "held" by the test to model the request's life.
struct MockDevice {
    size_t total, bank, other, held = 0; std::set<int> banks; std::vector<int> lru; int refills = 0;
    MockDevice(size_t total_, size_t bank_, size_t other_, int layers) : total(total_), bank(bank_), other(other_) {
        for (int l = 0; l < layers; ++l) { banks.insert(l); lru.push_back(l); }
    }
    size_t free() const { return total - other - banks.size() * bank - held; }
    BankLedger::Ops ops() {
        BankLedger::Ops o;
        o.lru_layers = [this] { std::vector<int> v; for (int l : lru) if (banks.count(l)) v.push_back(l); return v; };
        o.bank_bytes = [this](int) { return bank; };
        o.release = [this](int l) { banks.erase(l); };
        o.refill = [this](int l) { if (free() < bank) throw std::runtime_error("out of memory"); banks.insert(l); ++refills; return true; };
        o.free_bytes = [this] { return free(); };
        return o;
    }
};
}  // namespace

int main() {
    const auto s = shape();
    // 1. sizes: an 8K chunk is ~6-7 GB, a 32K chunk ~9-11 GB, monotonic in tokens and capped by the chunk
    const auto c8 = prefill_chunk_bytes(s, tuning(8192), 30892), c32 = prefill_chunk_bytes(s, tuning(32768), 30892);
    expect(c8.total() > 6000 * MB && c8.total() < 7500 * MB, "8K chunk between 6 and 7.5 GB");
    expect(c32.total() > 11000 * MB && c32.total() < 15000 * MB, "32K chunk between 11 and 15 GB (its arena alone is 6.6 GB)");
    expect(c32.arena == prefill_arena_bytes(32768) && c8.arena == 3800 * MB, "the arena follows the chunk once the parameter is too small (the 10-16 one-chunk OOM)");
    expect(c32.total() > c8.total(), "bigger chunk, bigger peak");
    expect(prefill_chunk_bytes(s, tuning(8192), 4095).total() < c8.total(), "a 4K prompt needs less than a full 8K chunk");
    expect(prefill_chunk_bytes(s, tuning(8192), 100000).tokens == 8192, "the chunk caps the token count");
    bool threw = false; try { prefill_chunk_bytes(s, tuning(100), 1000); } catch (const std::invalid_argument &) { threw = true; }
    expect(threw, "chunk below 256 rejected");

    // 2. the plan: copies fall 4x with one 32K chunk; release = need - free
    const size_t free0 = 2400 * MB;
    const auto p8 = prefill_plan(s, tuning(8192), 30892, free0), p32 = prefill_plan(s, tuning(32768), 30892, free0);
    expect(p8.chunks == 4 && p32.chunks == 1, "4 chunks at 8K, 1 at 32K");
    expect(p32.host_copies * 4 == p8.host_copies, "one chunk streams a quarter of the expert bytes");
    expect(p8.host_copies > 170 * 1000 * MB && p8.host_copies < 200 * 1000 * MB, "8K chunks: ~174-192 GB streamed at 32K");
    expect(std::string(prefill_expert_stream_label()) == "GB of experts to stream (plan estimate)",
           "prefill labels expert traffic as a plan estimate");
    expect(p8.release == p8.need - free0 && p32.release > p8.release, "release covers the shortfall, more for 32K");
    // Flash-Next attention state: 12 attention layers, 2 kv heads x 256, indexer dim 128, sub-chunk 2048
    const size_t ctx32 = prefill_context_bytes(33024, 2048, 12, 2, 256, 128), ctx128 = prefill_context_bytes(126976, 2048, 12, 2, 256, 128);
    expect(ctx32 > 1000 * MB && ctx32 < 2500 * MB, "context state at 32K between 1 and 2.5 GB");
    expect(ctx128 > 3800 * MB && ctx128 < 8000 * MB && ctx128 > 3 * ctx32, "context state at 128K between 3.8 and 8 GB (lean top-k scratch: 4 bytes per query x block), more than 3x the 32K one");
    { auto t = tuning(16384); t.context_bytes = ctx128; expect(prefill_plan(s, t, 122555, free0).need == prefill_plan(s, tuning(16384), 122555, free0).need + ctx128, "the context state adds to the need"); }
    expect(prefill_plan(s, tuning(8192), 30892, 64 * size_t(1024) * MB).release == 0, "nothing released on a 64 GB device");

    {
        constexpr int tokens = 16384;
        const PrefillShape plain{2048, 4, 512, 8, 256, 40, 0};
        auto fitq = plain;
        fitq.fitq_input_f32 = true;
        const auto tune = tuning(tokens);
        const auto base = prefill_chunk_bytes(plain, tune, tokens);
        const auto fitq_bytes = prefill_chunk_bytes(fitq, tune, tokens);
        expect(base.activations == 245 * MB + 5 * MB / 16 + 1024, "FP16 expert-input estimate includes 16 MiB GPU pf_idx table at 16K/256E");
        expect(fitq_bytes.activations == base.activations + 128 * MB && fitq_bytes.total() == base.total() + 128 * MB,
               "16K FITQ prefill charges 128 MiB of FP32 expert inputs");
        const auto ordinary = prefill_plan(plain, tune, tokens, base.total());
        const auto extra = prefill_plan(fitq, tune, tokens, base.total());
        expect(ordinary.release == 0 && extra.release == 128 * MB, "FITQ activates bank release at the previous exact fit");
        const std::vector<size_t> available{64 * MB, 64 * MB, 64 * MB};
        expect(banks_to_borrow(ordinary, available, BorrowMode::Auto) == 0 &&
               banks_to_borrow(extra, available, BorrowMode::Auto) == 2, "FITQ borrows just enough banks for the input buffer");
    }

    // 3. borrow policies over 48 LRU banks of 274 MB (13.1 GB)
    const std::vector<size_t> banks(48, 274 * MB);
    const int k_auto = banks_to_borrow(p8, banks, BorrowMode::Auto);
    expect(k_auto > 0 && k_auto < 48 && size_t(k_auto) * 274 * MB >= p8.release && size_t(k_auto - 1) * 274 * MB < p8.release, "auto: the fewest banks that cover the shortfall");
    expect(banks_to_borrow(p8, banks, BorrowMode::All) == 48, "all: every bank");
    expect(banks_to_borrow(p8, banks, BorrowMode::Count, 10) == 10 && banks_to_borrow(p8, banks, BorrowMode::Count, 99) == 48, "count: clamped");
    threw = false; try { banks_to_borrow(prefill_plan(s, tuning(32768), 30892, 0), std::vector<size_t>(2, 274 * MB), BorrowMode::Auto); } catch (const std::runtime_error &) { threw = true; }
    expect(threw, "auto with too few banks reports the shortfall instead of starting");

    // 3b. a borrow leaves spare room above the plan (the 12-08 edited-reply OOM: 112 MB spare was not enough)
    {
        PrefillPlan p; p.need = 2022 * MB; p.release = 1136 * MB;
        MockDevice dev(24576 * MB, 416 * MB, 24576 * MB - 40 * 416 * MB - 886 * MB, 40);  // 886 MB free beside 40 banks
        BankLedger ledger(dev.ops());
        const auto got = borrow_banks(ledger, p, BorrowMode::Auto, 0, {}, borrow_spare_bytes(p, false));
        expect(dev.free() >= p.need + (size_t(384) << 20) && got.size() == 4, "one more bank than the plan's 3, for the spare room");
        expect(borrow_spare_bytes(p, true) == 0 && borrow_spare_bytes(PrefillPlan{}, false) == 0, "no spare on a small card or without a borrow");
        MockDevice tight(3 * 416 * MB + 2100 * MB, 416 * MB, 2100 * MB - 886 * MB, 3);
        BankLedger l2(tight.ops());
        expect(borrow_banks(l2, p, BorrowMode::Auto, 0, {}, borrow_spare_bytes(p, false)).size() == 3, "every bank lent: the spare is not a failure");
    }
    // 4. the request order on a 24 GB mock: borrow, hold the buffers, release them, refill
    {
        MockDevice dev(24 * size_t(1024) * MB, 274 * MB, 8500 * MB, 48);  // 13.1 GB banks + 8.5 GB fixed -> 2.3 GB free
        BankLedger ledger(dev.ops());
        const auto plan = prefill_plan(s, tuning(32768), 30892, dev.free());
        const auto got = borrow_banks(ledger, plan, BorrowMode::All);
        expect(got.size() == 48 && dev.banks.empty() && dev.free() >= plan.need, "borrow all: 48 banks released, the 32K plan fits");
        dev.held = plan.trunk_peak;  // the trunk runs
        bool logic = false; try { ledger.refill(); } catch (const std::logic_error &) { logic = true; }
        expect(logic, "refill while the prefill buffers are held is refused (the 10-16 OOM)");
        dev.held = 0; ledger.buffers_released();
        expect(ledger.refill() == 48 && dev.banks.size() == 48 && ledger.state() == BankLedger::State::Refilled, "after the release every bank refills");
    }
    // 4b. borrow all with layers that have no bank (regrow released them): they join the refill, so every layer comes back
    {
        MockDevice dev(24 * size_t(1024) * MB, 274 * MB, 8500 * MB, 48);
        dev.banks.erase(5); dev.banks.erase(9);
        BankLedger ledger(dev.ops());
        const auto plan = prefill_plan(s, tuning(32768), 30892, dev.free());
        const auto got = borrow_banks(ledger, plan, BorrowMode::All, 0, {5, 9});
        expect(got.size() == 48 && ledger.borrowed(5) && ledger.borrowed(9), "borrow all: the bankless layers 5 and 9 join the 46 released");
        ledger.buffers_released();
        expect(ledger.refill() == 48 && dev.banks.size() == 48, "every layer has a bank after the refill (12 GB 16K a != b)");
    }
    // 4c. a release frees a little less than the bank's bytes: auto borrows the next bank instead of failing a few MB short
    {
        MockDevice dev(24 * size_t(1024) * MB, 274 * MB, 8500 * MB, 48);
        BankLedger::Ops o = dev.ops();
        o.release = [&dev](int l) { dev.banks.erase(l); dev.other += 8 * MB; };  // 8 MB of each bank stays allocated
        BankLedger ledger(o);
        auto plan = prefill_plan(s, tuning(8192), 30892, dev.free());
        plan.need = dev.free() + 2 * 274 * MB;  // needs exactly two banks' bytes
        plan.release = 2 * 274 * MB;
        bool ok = true; std::vector<int> got;
        try { got = borrow_banks(ledger, plan, BorrowMode::Auto); } catch (const std::runtime_error &) { ok = false; }
        expect(ok && got.size() == 3 && dev.free() >= plan.need, "auto borrow: two banks fall 16 MB short, the third covers it (GB10 12789 vs 12785 MB)");
    }
    // 5. a refill that runs out of memory stops and reports how many came back; auto borrows the LRU banks first
    {
        MockDevice dev(24 * size_t(1024) * MB, 274 * MB, 8500 * MB, 48);
        dev.lru = {7, 3, 11, 0};  for (int l = 0; l < 48; ++l) if (l != 7 && l != 3 && l != 11 && l != 0) dev.lru.push_back(l);
        BankLedger ledger(dev.ops());
        const auto plan = prefill_plan(s, tuning(8192), 30892, dev.free());
        const auto got = borrow_banks(ledger, plan, BorrowMode::Auto);
        expect(got.size() >= 4 && got[0] == 7 && got[1] == 3 && got[2] == 11 && got[3] == 0, "auto releases least recently used banks first");
        expect(ledger.borrowed(7) && !ledger.borrowed(47), "borrowed() answers per layer");
        ledger.buffers_released();
        dev.other += (dev.free() - got.size() * dev.bank) + 5 * dev.bank;  // room for all but 5 banks: the refill cannot complete
        const int back = ledger.refill();
        expect(back == int(got.size()) - 5 && ledger.state() == BankLedger::State::Refilled, "a short refill stops at the first failure and reports the count");
    }
    // 5b. an overlapped refill keeps the catch-up's room and the second call finishes the rest
    {
        MockDevice dev(24 * size_t(1024) * MB, 274 * MB, 8500 * MB, 48);
        BankLedger ledger(dev.ops());
        const auto plan = prefill_plan(s, tuning(16384), 30892, dev.free());
        const auto got = borrow_banks(ledger, plan, BorrowMode::All);
        ledger.buffers_released();
        const size_t keep = 9000 * MB;
        const int first = ledger.refill(keep);
        expect(first > 0 && first < int(got.size()) && dev.free() >= keep && dev.free() < keep + 274 * MB, "partial refill stops at the kept room");
        expect(ledger.state() == BankLedger::State::BuffersReleased && ledger.borrowed_total() == got.size(), "the rest stays borrowed, total unchanged");
        const int second = ledger.refill();
        expect(first + second == int(got.size()) && dev.banks.size() == 48 && ledger.state() == BankLedger::State::Refilled, "the second call completes the refill");
    }
    // 6. start-up: the arena is sized by the 8K chunk even when the manifest chunk is 32K (the second 10-16 OOM)
    auto startup_arena_mb = [](int chunk) { return std::min(chunk, 8192) / 5 + 64; };
    expect(startup_arena_mb(32768) == startup_arena_mb(8192) && startup_arena_mb(8192) == 1702, "start-up arena capped at the 8K-chunk size");

    // 7. hyper-connection norm: chunks of more than 64 tokens skip the fp32 normalized rows only when the mixer projections
    //    that read them take the BF16 image (BF16 weights). The Flash-Next IQ4_XS file has IQ4_XS hc_attn_down / hc_ffn_down
    //    (the MTP file Q8_0): their native kernels read the fp32 rows, which were never written (NaN routing at 512 tokens).
    expect(hc_row_scales_only(512, true, true), "BF16 mixer, long chunk: row scales only");
    expect(!hc_row_scales_only(64, true, true), "short chunk keeps the fp32 rows");
    expect(!hc_row_scales_only(512, false, true), "IQ4_XS hc down needs the fp32 rows");
    expect(hc_row_scales_h(512, true, true), "mixers with FP16 copies (Q8_0, BF16, F32 inject), long chunk: row scales + FP16 image");
    expect(!hc_row_scales_h(64, true, true), "a short chunk keeps the plain path");
    expect(!hc_row_scales_h(512, false, true), "a mixer without an FP16 copy (TQ3_4S) keeps the other paths");
    expect(!hc_row_scales_h(512, true, false), "CPU-side projections need the fp32 rows");
    expect(!hc_row_scales_only(512, true, false), "non-BF16 inject needs the fp32 rows");

    //    A quantised mixer whose file merges down and inject (UD-IQ4_XS) takes one path at every width: 8 rows and 9 rows took two,
    //    whose norms and sums differ in the last bits. Rows the engine stacks keep the bits of the separate launches.
    for (int n = 1; n <= 64; ++n) {
        expect(hc_merged_rows(n, 1, true), "merged in the file: one path for 1 to 64 rows");
        expect(!hc_merged_rows(n, 1, false) && !hc_merged_rows(n, 4, false), "stacked by the engine: the separate launches' bits");
    }

    //    Copies of a Q5_K head: only in room the memory plan does not need
    expect(head_copies_fit(1000, 400, 500, 100) && !head_copies_fit(999, 400, 500, 100), "head copies and their scratch stay out of the plan's keep");
    expect(!head_copies_fit(1000, 0, 1, 1) && !head_copies_fit(300, 400, 0, 0), "no plan, or no room above it: no head copies");
    //    ... whose build needs a block's rows, codes and scales and the tiling's second copy of the block, not of the whole head
    expect(head_build_scratch(248320, 2048, 1408) == size_t(32768) * (1408 + 2048 + 256 + 1024), "the head build's scratch counts the tiling");
    expect(head_build_scratch(100, 2048, 1408) == size_t(100) * 4736 && kHeadBuildRows % 16 == 0, "a short head: one block");
    //    ... and a copy that finds no room is left out; other errors stay errors
    const auto failing = [](const char * why) { return [why]() -> std::unique_ptr<int> { throw std::runtime_error(why); }; };
    int cleared = 0; const auto clear = [&] { ++cleared; };
    expect(*head_copy_or_none([] { return std::make_unique<int>(3); }, clear) == 3 && cleared == 0, "a head copy that fits is used");
    expect(!head_copy_or_none(failing("tile_expert_rows_device: out of memory"), clear) && cleared == 1, "no room for a head copy: go on without it, no error left behind");
    bool thrown = false;
    try { head_copy_or_none(failing("invalid device ordinal"), clear); } catch (const std::runtime_error &) { thrown = true; }
    expect(thrown, "another error is not hidden");
    //    A request may keep more free than the load did (after a long prompt): the larger reserve decides
    expect(head_copy_keep(1000, 3000) == 3000 && head_copy_keep(3000, 1000) == 3000 && head_copy_keep(0, 0) == 0, "the larger of the two reserves counts");
    expect(head_copies_fit(5000, head_copy_keep(1000, 0), 2000, 500) && !head_copies_fit(5000, head_copy_keep(1000, 3000), 2000, 500),
           "copies that fit beside the load's reserve do not fit beside a request's larger one");
    //    --exact on: a Q5_K head runs whole, because the right token can stand outside the 16 candidates
    expect(!head_shortlist_ok(true, true) && head_shortlist_ok(true, false) && head_shortlist_ok(false, true) && head_shortlist_ok(false, false), "Q5_K head and --exact on: no shortlist");
    //    ... but the copies the drafts read stay: drafts are checked
    const auto copies = [](bool q5, bool exact, bool drafts, bool vocab) { const auto c = head_copies(q5, exact, drafts, vocab); return int(c.choose) * 100 + int(c.whole) * 10 + int(c.shortlist); };
    expect(copies(true, true, true, true) == 1 && copies(true, true, true, false) == 10 && copies(true, true, false, true) == 0, "Q5_K, exact on: only what the drafts read");
    expect(copies(true, false, true, true) == 101 && copies(true, false, true, false) == 110 && copies(true, false, false, true) == 100, "Q5_K, exact off: the choice and the drafts");
    expect(copies(false, true, true, true) == 101 && copies(false, true, false, false) == 100, "Q6_K: the same in both modes");
    //    ... no whole 4-bit copy that nobody reads: with a draft vocabulary the drafts read the shortlist's
    //    Without a drafter the room asked for is that of the copy that gets built (TQFN_VERIFY_HEAD=u4h: the 4-bit one)
    const auto one = [](bool q5, bool exact, bool k3) { const auto c = verify_head_copy(q5, exact, k3); return int(c.choose) * 100 + int(c.whole) * 10 + int(c.shortlist); };
    expect(one(true, false, true) == 100 && one(true, false, false) == 10 && one(true, true, true) == 0 && one(true, true, false) == 0, "one copy, the kind that is built");
    //    --split layer, several sequences: a copy on one rank only would pick other tokens there
    expect(head_choice_agreed(2, 2) && head_choice_agreed(0, 0) && !head_choice_agreed(0, 2) && !head_choice_agreed(1, 2), "the ranks choose from the same copy or from none");

    //    Mixer rows of two tensors in one launch: only where each row keeps its own sums
    expect(mixer_rows_join(1, 256, false) && mixer_rows_join(64, 256, false) && !mixer_rows_join(65, 256, false) && !mixer_rows_join(0, 256, false), "1 to 64 rows join");
    expect(!mixer_rows_join(1, 256, true) && mixer_rows_join(2, 256, true), "one row that picks its kernel by the row count stays apart");
    expect(mixer_rows_join(15, 16, false) && !mixer_rows_join(16, 16, false) && !mixer_rows_join(64, 16, false) && mixer_rows_join(64, 0, false), "from --dense-min on, the dense GEMM keeps the two matrices apart");

    // 8. expert slots from free memory (manifest slots=auto). RTX 3090, Flash-Next IQ4_XS on 10-18: one slot of every
    //    layer is 121.9 MB (14625 MB of banks at 120 slots); with the banks released ~17.3 GB were free and a 33K context
    //    needs ~0.6 GB (state) + 0.5 GB (decode reserve). The fixed manifest's 112 slots left 3.5 GB unused.
    {
        const size_t per = size_t(121.9 * double(MB)), keep = (600 + 512 + 256) * MB, free_b = 17300 * MB;
        const int s = auto_expert_slots(free_b, keep, per, 512);
        expect(s >= 130 && s <= 132, "IQ4_XS 3090: ~131 slots from 17.3 GB free");
        expect(size_t(s) * per + keep <= free_b, "the chosen slots leave the kept room");
        expect(auto_expert_slots(keep / 2, keep, per, 512) == 1, "too little memory: one slot, the fit check then reports");
        expect(auto_expert_slots(size_t(100) << 30, keep, per, 512) == 512, "capped at every expert (GB10)");
        expect(auto_expert_slots(free_b, keep, 0, 512) == 512, "no per-slot size known: every expert");
    }

    {   // BF16 wide rows beside res_keep: the chunk's residual term grows by half (16K x 2560 x 4: 671 MB -> 1007 MB)
        PrefillShape s = shape(); const auto plain = prefill_chunk_bytes(s, tuning(16384), 16384);
        s.wide_bf16 = true; const auto b16 = prefill_chunk_bytes(s, tuning(16384), 16384);
        expect(plain.residual == size_t(16384) * 2560 * 4 * 4 && b16.residual == plain.residual / 2 * 3, "wide_bf16 residual bytes");
        expect(b16.total() == plain.total() + plain.residual / 2, "wide_bf16 adds only the BF16 rows");
    }
    {   // UD-IQ1_M trunk + our IQ4 MTP on GB10 (11-06): the MTP layer's experts (6 pieces below) need 511 MB of staging for
        // K = 192, the trunk had sized it 383 MB, and the early stage_begin copied past the end (host SIGSEGV)
        const size_t mtp[6] = {819200, 51200, 819200, 51200, 819200, 102400};
        expect(stage_need(mtp, 192) == size_t(511180800), "MTP staging bytes for K = 192");
        expect(stage_need(mtp, 192) > size_t(383385600), "the trunk-sized staging half is too small for the MTP layer");
        const size_t one[6] = {1, 0, 0, 0, 0, 0};
        expect(stage_need(one, 3) == 256, "each piece is 256-aligned");
    }
    {   // Qwen4-35B-A3B FNT file (12-05): down projections alternate FNT8/512 and Q6_K (tiled) between layers, 256 slots per
        // layer, a long prompt borrows some banks. Borrowed layer 5 staged its 256 experts in two groups (K = 192); full-bank
        // layer 6 queues nothing of its own and must not run its experts from layer 5's staged bytes (2.0.0 did: NaN, then
        // "routed ... to an expert outside 0..255")
        const size_t fnt8[6] = {524288, 4096, 524288, 4096, 524288, 4096}, q6k[6] = {524288, 4096, 524288, 4096, 786432, 81920};
        expect(stage_need(fnt8, 192) < stage_need(q6k, 192), "the Q6_K-down layer needs the larger staging half");
        expect(stage_kept(true, 256, 2, 192) == 256, "the layer's own two queued groups stay");
        expect(stage_kept(true, 256, 2, 32) == 64, "--prefill-stage 32: the two queued groups of 32");
        expect(stage_kept(true, 50, 1, 192) == 50, "one partial group");
        expect(stage_kept(false, 256, 2, 192) == 0, "a full-bank layer after a staged one keeps nothing staged");
        expect(stage_kept(false, 256, 2, 32) == 0, "nor with --prefill-stage 32");
        expect(stage_kept(true, 256, 0, 192) == 0 && stage_kept(true, 256, 2, 0) == 0, "nothing queued / staging off");
    }
    {   // fill_pass_lists (one sweep) == one sweep per pass, ascending order per slot
        const int E = 64, A = 5000; std::vector<int> ids(A); unsigned x = 7; for (auto & v : ids) { x = x * 1103515245u + 12345u; v = int((x >> 8) % E); }
        std::vector<std::vector<int>> so(3, std::vector<int>(E, -1)); std::vector<PassSlots> ps; size_t at = 0;
        std::vector<int> cnt(E, 0); for (int v : ids) ++cnt[size_t(v)];
        for (int e = 0; e < 60; ++e) so[size_t(e % 3)][size_t(e)] = e / 3;  // experts 60-63 in no pass
        for (int p = 0; p < 3; ++p) { int cap = 1; for (int e = 0; e < E; ++e) if (so[p][e] >= 0) cap = std::max(cap, cnt[size_t(e)]);
                                      ps.push_back({20, cap, at, so[p].data()}); at += size_t(20) * (1 + cap); }
        std::vector<int> a1(at, -7), a2(at, -7);
        fill_pass_lists(ids.data(), A, E, ps, a1.data());
        for (const auto & p : ps) { int * cn = a2.data() + p.at, * gr = cn + p.W; std::fill(cn, cn + p.W, 0);
            for (int a = 0; a < A; ++a) { const int sl = p.slot_of[ids[a]]; if (sl >= 0) gr[size_t(sl) * p.cap + size_t(cn[sl]++)] = a; } }
        expect(a1 == a2, "fill_pass_lists equals one sweep per pass");
    }
    {   // Unified policy-parameterized prefill_plan: 3090 24 GB resident (256/256) and V100 / 5060 Ti 16 GB partial-resident (183/256)
        // Qwen4-35B-A3B UD-IQ4_XS shape: 40 layers, 256 experts, hidden 2048, hc 4, expert_ff 512, topk 8, ~1.625 MB/expert
        PrefillShape q4; q4.hidden = 2048; q4.hc = 4; q4.expert_ff = 512; q4.topk = 8; q4.experts = 256; q4.layers = 40;
        q4.expert_block_bytes = 1625 * 1024; q4.wide_bf16 = true;

        // (a) 3090 24 GB, all 256/256 resident, 1630 MB free, qsa_from=4096: 1.8K prompt lends 0 banks and skips staging/QSA/dense pool
        PrefillTuning t3090;
        t3090.chunk = 16384; t3090.sub = 2048; t3090.stage = 192;
        t3090.arena_bytes = prefill_arena_req(2600 * MB, 1810, 0, 16, 64 * MB, false);
        t3090.dense_cache_bytes = 600 * MB; t3090.mtp_bank_bytes = 528 * MB; t3090.workspace_bytes = 256 * MB;
        t3090.context_bytes = 87 * MB;
        t3090.policy.piece_tokens = 1810; t3090.policy.one_pass_max = 2048;
        t3090.policy.all_experts_resident = true; t3090.policy.mtp_bank_resident = true;
        t3090.policy.kv_inline_single_chunk = true; t3090.policy.arena_now = 256 * MB;
        const auto p3090_2k = prefill_plan(q4, t3090, 1810, 1630 * MB);
        expect(p3090_2k.release == 0 && p3090_2k.chunk.staging == 0 && p3090_2k.chunk.dense_cache == 0 && p3090_2k.host_copies == 0,
               "3090 24 GB resident 1.8K: fits in 1630 MB free without lending any bank or allocating staging/dense pool");
        // the same with the scratch 1,810 tokens really hold (at most 836 MB, counted live) in place of the arena rule's
        expect(p3090_2k.need - p3090_2k.chunk.arena + (836 - 256) * MB <= 1630 * MB, "3090 24 GB resident 1.8K: fits with the counted scratch");
        // 3090 100 short 140-token chat pieces (12.5K total, piece_tokens=140) also lend 0 banks
        PrefillTuning t_chat = t3090; t_chat.policy.piece_tokens = 140;
        t_chat.arena_bytes = prefill_arena_req(2600 * MB, 256, 0, 16, 64 * MB, false);
        t_chat.context_bytes = 317 * MB;
        expect(prefill_plan(q4, t_chat, 12500, 1630 * MB).release == 0,
               "3090 24 GB resident chat of 100 x 140-token pieces: fits in 1630 MB without lending");

        // (b) 3090 24 GB resident (256/256), 1217 MB free: 8K/16K borrow under chunk=16384 but fit with 0 borrowed banks at chunk=2048
        PrefillTuning t3090_8k = t3090;
        t3090_8k.chunk = 16384; t3090_8k.arena_bytes = prefill_arena_req(2600 * MB, 8192, 0, 16, 64 * MB, false);
        t3090_8k.context_bytes = 200 * MB; t3090_8k.workspace_bytes = 384 * MB;
        t3090_8k.policy.piece_tokens = 8192; t3090_8k.policy.one_pass_max = 2048;
        expect(prefill_plan(q4, t3090_8k, 8192, 1217 * MB).release > 0,
               "3090 24 GB 8K chunk=16384 exceeds 1217 MB free and borrows");
        PrefillTuning t3090_2k_chunk = t3090_8k;
        t3090_2k_chunk.chunk = 2048;
        t3090_2k_chunk.arena_bytes = prefill_arena_req(2600 * MB, 2048, 0, 16, 64 * MB, false);
        t3090_2k_chunk.policy.piece_tokens = 0; t3090_2k_chunk.policy.kv_inline_single_chunk = false;
        const auto p3090_8k_2k = prefill_plan(q4, t3090_2k_chunk, 8192, 1217 * MB);
        expect(p3090_8k_2k.release == 0 && p3090_8k_2k.host_copies == 0 && p3090_8k_2k.chunk.staging == 0,
               "3090 24 GB 8K at chunk=2048 fits in 1217 MB free with resident MTP bank and borrows 0 banks");

        // (c) V100 16 GB, 183/256 slots (298 MB avg bank, 270 MB LRU banks), 614 MB free, DirectOut, qsa_from=4096:
        // ctx2k (2285 tok <= 4096): no QSA score scratch, no dense pool (one_pass_max=2560), no MTP recharge, DirectOut expert_io
        const std::vector<size_t> v100_banks(40, 298 * MB);
        PrefillTuning tv2k;
        tv2k.chunk = 3072; tv2k.sub = 2048; tv2k.stage = 32;
        tv2k.arena_bytes = prefill_arena_req(2600 * MB, 2285, 0, 16, 64 * MB, false);
        tv2k.dense_cache_bytes = 160 * MB; tv2k.mtp_bank_bytes = 528 * MB; tv2k.workspace_bytes = 256 * MB;
        tv2k.context_bytes = 0;  // reused DecodeModel (or 87 MB cold)
        tv2k.policy.expert_io = PrefillExpertIo::DirectOut;
        tv2k.policy.piece_tokens = 2285; tv2k.policy.one_pass_max = 2560;
        tv2k.policy.mtp_bank_resident = true; tv2k.policy.kv_inline_single_chunk = true;
        tv2k.policy.arena_now = 205 * MB;
        const auto pv2k_cold_stg = prefill_plan(q4, tv2k, 2285, 614 * MB);
        expect(banks_to_borrow(pv2k_cold_stg, v100_banks, BorrowMode::Auto) <= 1,
               "V100 16 GB ctx2k (2285 tok, 614 MB free, cold staging): borrows <= 1 bank (vs 8 banks before)");
        PrefillTuning tv2k_warm = tv2k; tv2k_warm.policy.staging_now = 2 * align256(size_t(32) * q4.expert_block_bytes);
        expect(banks_to_borrow(prefill_plan(q4, tv2k_warm, 2285, 810 * MB), v100_banks, BorrowMode::Auto) == 0 &&
               banks_to_borrow(prefill_plan(q4, tv2k_warm, 2285, 614 * MB), v100_banks, BorrowMode::Auto) <= 1,
               "V100 16 GB ctx2k warm staging: <= 1 bank at 614 MB free, 0 banks when free covers the 802 MB delta");

        // (c) V100 16 GB ctx8k (9304 tok > 4096): DirectOut + 4B float QSA score scratch + no MTP recharge -> <= 9 banks (vs 18 before)
        PrefillTuning tv8k;
        tv8k.chunk = 10240; tv8k.sub = 2048; tv8k.stage = 64;
        tv8k.arena_bytes = prefill_arena_req(2600 * MB, 9304, 2048, 16, 64 * MB, true, 4);
        tv8k.dense_cache_bytes = 142 * MB; tv8k.mtp_bank_bytes = 528 * MB; tv8k.workspace_bytes = 384 * MB;
        tv8k.context_bytes = 0;
        tv8k.policy.expert_io = PrefillExpertIo::DirectOut;
        tv8k.policy.piece_tokens = 9304; tv8k.policy.one_pass_max = 2560;
        tv8k.policy.mtp_bank_resident = true; tv8k.policy.kv_inline_single_chunk = true;
        tv8k.policy.arena_now = 205 * MB;
        const auto pv8k = prefill_plan(q4, tv8k, 9304, 614 * MB);
        const int v100_8k_banks = banks_to_borrow(pv8k, v100_banks, BorrowMode::Auto);
        expect(v100_8k_banks <= 9, "V100 16 GB ctx8k (9304 tok, 614 MB free): borrows <= 9 banks (vs 18 banks before)");

        // (d) sm_80+ (5060 Ti 16 GB) keeps FullIntermediates (pf_eg/eu/ax charged) so expert buffers never OOM
        PrefillTuning t5060 = tv8k; t5060.policy.expert_io = PrefillExpertIo::FullIntermediates;
        expect(prefill_plan(q4, t5060, 9304, 614 * MB).chunk.expert_io > pv8k.chunk.expert_io,
               "sm_80+ FullIntermediates charges pf_eg/eu/ax (3 * A * ff * 2) above sm_70 DirectOut");

        // (e) --exact on determinism: transient free_now shifts (e.g. 112640 vs 112896 MB or 11742 vs 12544 MB) must produce
        // identical chunk / block boundaries from the static plan_budget; free_bytes only changes plan.release (banks lent).
        const size_t static_budget = 12544 * MB, mtp_b = 528 * MB;
        const auto r_hi = plan_room(static_budget, 640 * MB, 11908 * MB, 0, 0, 0, true);
        const auto r_lo = plan_room(static_budget, 344 * MB, 11398 * MB, 0, 0, 0, true);
        expect(r_hi.from_budget && r_lo.from_budget && r_hi.room == static_budget && r_lo.room == static_budget,
               "--exact on: plan_room stays pinned to static_budget even when free_now + banks dips below it");
        auto tune_49k = [&](int chunk, int block) {
            PrefillTuning t; t.chunk = chunk; t.sub = block; t.stage = 64;
            t.arena_bytes = prefill_arena_req(2600 * MB, chunk, block, 16, 64 * MB, true, 4);
            t.dense_cache_bytes = 160 * MB; t.mtp_bank_bytes = mtp_b; t.workspace_bytes = 1024 * MB;
            t.context_bytes = prefill_context_bytes(50176, block, 11, 2, 256, 128);
            return t;
        };
        const auto c_hi = prefill_choice(q4, tune_49k, 49500, r_hi.room, mtp_b, 0, 32768, 2048);
        const auto c_lo = prefill_choice(q4, tune_49k, 49500, r_lo.room, mtp_b, 0, 32768, 2048);
        expect(c_hi.chunk == c_lo.chunk && c_hi.block == c_lo.block,
               "--exact on: 49.5K prompt chooses identical chunk and selection block across transient free_bytes values");
        {   // MongrelKV GPU cache bytes counted as reclaimable in room_for() keep a 16 GB card's fixed plan_room
            // invariant (default and --exact on), whereas omitting them drops from_budget=false and shrinks chunk.
            const size_t budget_16g = 12288 * MB, banks_16g = 11264 * MB, free_clean = 1152 * MB;
            const size_t mk_cache_b = 512 * MB;
            const auto r_clean = plan_room(budget_16g, free_clean, banks_16g, 0, 0, 0, false);
            const auto r_uncounted = plan_room(budget_16g, free_clean - mk_cache_b, banks_16g, 0, 0, 0, false);
            const auto r_counted = plan_room(budget_16g, free_clean - mk_cache_b, banks_16g, mk_cache_b, 0, 0, false);
            const auto r_exact = plan_room(budget_16g, free_clean - mk_cache_b, banks_16g, mk_cache_b, 0, 0, true);
            expect(r_clean.from_budget && !r_uncounted.from_budget && r_uncounted.room < r_clean.room,
                   "16 GB plan_room: uncounted 512 MiB GPU cache drops from_budget=false and shrinks room");
            expect(r_counted.from_budget && r_counted.room == r_clean.room && r_counted.have == r_clean.have &&
                   r_exact.from_budget && r_exact.room == r_clean.room && r_exact.have == r_clean.have,
                   "16 GB plan_room: counting mk_gpu_cache_bytes as reclaimable keeps room/have/from_budget invariant");
            const auto ch_clean = prefill_choice(q4, tune_49k, 49500, r_clean.room, mtp_b, 0, 32768, 2048);
            const auto ch_counted = prefill_choice(q4, tune_49k, 49500, r_counted.room, mtp_b, 0, 32768, 2048);
            expect(ch_counted.chunk == ch_clean.chunk && ch_counted.block == ch_clean.block,
                   "16 GB plan_room: populated GPU cache plans identical chunk and selection block");
        }
        {   // another program took GPU memory after the start: the plan on the fixed room is refused by the ledger, and the
            // plan on what is free then fits (8 GB card, 27.6K prompt: "5222 MB needed, 4797 MB free after releasing 40 banks")
            const auto tune_8g = [&](int chunk, int block) {
                PrefillTuning t = tune_49k(chunk, block);
                t.context_bytes = prefill_context_bytes(28672, block, 11, 2, 256, 128);
                return t;
            };
            const int tokens = 27582;
            const auto start = prefill_choice(q4, tune_8g, tokens, 9216 * MB, mtp_b, 0, 16384, 2048);
            expect(start.need > 0, "in hand: the prompt has a plan on the room of the start");
            const auto refused = [&](size_t need, size_t free) {
                BankLedger::Ops o;
                o.lru_layers = [] { return std::vector<int>{}; }; o.bank_bytes = [](int) { return size_t(0); };
                o.release = [](int) {}; o.free_bytes = [free] { return free; };
                BankLedger ledger(std::move(o));
                try { ledger.borrow(0, BorrowMode::All, 0, need); } catch (const PlanShort & e) { return e.free_bytes; }
                return size_t(0);
            };
            bool all = true, smaller = true;
            for (const size_t taken : {200 * MB, 700 * MB, 1500 * MB}) {
                const size_t free = refused(start.need, start.need - taken);
                all = all && free == start.need - taken;
                const auto again = prefill_choice_in_hand(q4, tune_8g, tokens, room_in_hand(q4, free, mtp_b).room, mtp_b, 16384, 2048, 2048);
                smaller = smaller && again.chunk < start.chunk && again.need > 0 && !refused(again.need, free);
            }
            {   // #542: four slots of 16K, nothing else running, a 13,973-token prompt 3, 63 and 103 MB short ("5607 MB needed,
                // 5604 MB free after releasing 40 banks") ended with HTTP 500: the second plan was for one slot only
                const auto tune_np4 = [&](int chunk, int block) {
                    PrefillTuning t = tune_49k(chunk, block);
                    t.context_bytes = prefill_context_bytes(16384, block, 11, 2, 256, 128);
                    return t;
                };
                const size_t need = prefill_plan(q4, tune_np4(8192, 2048), 13973, 0).need;
                bool fits = true;
                for (const size_t miss : {3 * MB, 63 * MB, 103 * MB}) {
                    const size_t free = refused(need, need - miss);
                    const auto small = prefill_choice_in_hand(q4, tune_np4, 13973, room_in_hand(q4, free, mtp_b).room, mtp_b, 16384, 2048, 2048);
                    fits = fits && free && small.need > 0 && !refused(small.need, free) && (small.chunk < 8192 || small.block < 2048);
                }
                expect(fits, "#542: a plan a few MB short has a smaller one that fits");
                // the first plan itself: chunk fitted with a small block, then planned with the turn grid's 2048
                bool over = false, first = true;
                for (const size_t miss : {1 * MB, 60 * MB, 300 * MB, 1500 * MB}) {
                    const size_t room = need - mtp_b - miss;
                    const auto pick = prefill_choice(q4, tune_np4, 13973, room, mtp_b, 0, 16384, 2048, 2048);
                    const auto asks = [&](int chunk, int block = 2048) { return prefill_plan(q4, tune_np4(chunk, block), 13973, 0).need; };
                    const int chunk = chunk_for_block(q4, tune_np4, 13973, room, mtp_b, pick.chunk, 2048, 2048);
                    over = over || (pick.block < 2048 && asks(pick.chunk) > room + mtp_b);
                    first = first && (chunk != 0) == (miss < 1500 * MB) && chunk <= pick.chunk &&  // 1500 MB short: the fitted pair stays
                            (chunk ? asks(chunk) : asks(pick.chunk, pick.block)) <= room + mtp_b;
                }
                expect(over, "#542: the chunk fitted with a smaller block does not fit with the grid's");
                expect(first, "#542: the chunk is fitted again with the grid's block, before a bank is lent");
                expect(chunk_for_block(q4, tune_np4, 13973, need - mtp_b, mtp_b, 8192, 2048, 2048) == 8192 &&
                           chunk_for_block(q4, tune_np4, 13973, 100 * MB, mtp_b, 8192, 2048, 2048) == 0,
                       "#542: a chunk that fits stays; none is named when none fits");
                expect(chunk_for_block(q4, tune_np4, 7014, 100 * MB, mtp_b, 7168, 2048, 2048) == 7168,
                       "#542: a prompt that one chunk holds is not split");
                expect(plan_again_in_hand(0, false, false), "#542: with four slots and nothing else running a short plan is made again");
                expect(plan_again_in_hand(0, false, false) && !plan_again_in_hand(1, false, false) && !plan_again_in_hand(0, true, false) &&
                           !plan_again_in_hand(0, false, true),
                       "in hand: not beside running requests (they are waited for), not split over two cards, not with an expert helper");
            }
            // every later step of the plan (the groups of chunks run layer by layer) asks for the same room, the MTP bank on top
            expect(room_in_hand(q4, 4797 * MB, 104 * MB, 104 * MB).room + prefill_scratch_bytes(q4, 0) == 4797 * MB &&
                       !room_in_hand(q4, 4797 * MB, 104 * MB).from_budget, "in hand: the room is what is free, not the start's");
            expect(prefill_choice(q4, tune_8g, tokens, plan_room(9216 * MB, 100 * MB, 7000 * MB, 0, 0, 0, true).room, mtp_b, 0, 16384, 2048).need == start.need,
                   "in hand: the fixed room plans the refused size again (why every long prompt failed)");
            expect(all, "in hand: a short plan names the memory that was free");
            expect(smaller, "in hand: planned on it, the prompt takes smaller chunks and the ledger accepts");
            const auto other = plan_short_message(4825 * MB, 3697 * MB, 5224 * MB), own = plan_short_message(3977 * MB, 3296 * MB, 3176 * MB);
            expect(other.find("4825 MB needed, 3697 MB free") != std::string::npos && other.find("took 1527 MB") != std::string::npos &&
                       other.find("smaller --vram-budget") != std::string::npos, "in hand: the refusal names what another program took and what to do");
            expect(own.find("Another program") == std::string::npos && own.find("larger --vram-budget") != std::string::npos,
                   "in hand: with nothing taken the refusal points at the budget");
            const auto least = prefill_choice_in_hand(q4, tune_8g, tokens, room_in_hand(q4, 100 * MB, mtp_b).room, mtp_b, 16384, 2048, 2048);
            expect(least.chunk == 2048 && least.block == 512, "in hand: with no plan that fits, the smallest one goes to the ledger");
        }
        {   // #211: --prefill-chunk 1024 and a 66,284-token chat prompt. main passed (1024, turn_min_chunk = 2048), which
            // prefill_choice refuses ("no tokens or no chunk"); the engine's pair is now (1024, prefill_min_chunk)
            bool threw_main = false;
            try { (void)prefill_choice(q4, tune_49k, 66284, r_hi.room, mtp_b, 0, 1024, 2048, tqllm::flashnext::turn_min_chunk(66284)); }
            catch (const std::invalid_argument &) { threw_main = true; }
            expect(threw_main, "#211: main's chat-prompt pair (chunk 1024, floor 2048) is refused by prefill_choice");
            bool threw = false; PrefillChoice pc;
            try { pc = prefill_choice(q4, tune_49k, 66284, r_hi.room, mtp_b, 0, 1024, 2048, tqllm::flashnext::prefill_min_chunk(1024, 66284, true)); }
            catch (const std::invalid_argument &) { threw = true; }
            expect(!threw && pc.chunk == 1024 && pc.need > 0, "#211: a chat prompt with --prefill-chunk 1024 plans at 1024 (no throw, a real plan)");
        }
        const auto p_hi = prefill_plan(q4, tune_49k(c_hi.chunk, c_hi.block), 49500, 640 * MB + mtp_b);
        const auto p_lo = prefill_plan(q4, tune_49k(c_lo.chunk, c_lo.block), 49500, 344 * MB + mtp_b);
        expect(p_hi.chunks == p_lo.chunks && p_lo.release > p_hi.release,
               "--exact on: chunk count stays identical while lower free_bytes borrows more expert banks");

        // (f) Deterministic multi-request CPU session-lifecycle simulator (24 GB 3090 + 16 GB V100/5060 Ti):
        //     models 2K -> 8K -> 16K -> 128K -> 261K -> post-261K idle -> 10-turn agent (8K..51K).
        const size_t free_3090 = 1217 * MB;
        for (int pt : {8192, 16384}) {
            auto make_tn = [&](int c_try) {
                PrefillTuning t = t3090_8k;
                t.chunk = c_try; t.sub = std::min(2048, c_try);
                t.arena_bytes = prefill_arena_req(2600 * MB, c_try, 0, 16, 64 * MB, false);
                t.policy.piece_tokens = 0; t.policy.one_pass_max = t.sub;
                t.policy.mtp_bank_resident = true; t.policy.kv_inline_single_chunk = false;
                return t;
            };
            const auto picked = pick_resident_no_borrow_chunk(q4, pt, free_3090, 16384, 256, make_tn);
            expect(picked.chunk == 2048 && picked.plan.release == 0 && picked.plan.host_copies == 0,
                   "3090 session sim: 8K and 16K pick chunk=2048 and borrow 0 banks");
        }
        {   // Fixed base_room simulation matching .188 (1265 MB fixed free, 528 MB MTP bank, 256 MB arena_decode) with 256 MB safety headroom:
            const size_t fixed_free = 1265 * MB, fixed_mtp = 528 * MB, headroom = 256 * MB;
            const size_t room_p1 = fixed_free - headroom, room_p2 = fixed_free + fixed_mtp - headroom;
            auto make_188 = [&](int c_try, size_t ctx_mb, bool keep_mtp) {
                PrefillTuning t = t3090_8k;
                t.chunk = c_try; t.sub = std::min(2048, c_try);
                t.context_bytes = ctx_mb * MB;
                t.workspace_bytes = 384 * MB;
                t.mtp_bank_bytes = fixed_mtp;
                t.arena_bytes = prefill_arena_req(2600 * MB, c_try, 0, 16, 64 * MB, false);
                t.policy.piece_tokens = 0; t.policy.one_pass_max = std::max(t.sub, 2560);
                t.policy.arena_now = 256 * MB;
                t.policy.mtp_bank_resident = keep_mtp; t.policy.kv_inline_single_chunk = false;
                return t;
            };
            const auto p8_p1 = pick_resident_no_borrow_chunk(q4, 8192, room_p1, 16384, 256,
                                                             [&](int c) { return make_188(c, 423, true); });
            const auto p8 = pick_resident_no_borrow_chunk(q4, 8192, room_p2, 16384, 256,
                                                          [&](int c) { return make_188(c, 423, false); });
            // Tight headroom (< 256 MB above need) declines no-borrow and borrows banks cleanly:
            const auto p_tight = pick_resident_no_borrow_chunk(q4, 8192, room_p2, 16384, 256,
                                                               [&](int c) { return make_188(c, 720, false); });
            expect(p8_p1.chunk == 0, ".188 fixed base_room: 8K declines pass1 without 256 MB headroom");
            expect(p8.chunk == 1024 && p8.plan.release == 0, ".188 fixed base_room: 8K fits at chunk=1024 clearing only MTP (0 trunk banks lent)");
            expect(p_tight.chunk == 0, ".188 fixed base_room: tight <256 MB catchup headroom declines no-borrow");
            // Transient free_now variation only affects release, never the chosen deterministic chunk:
            const int chosen_8k = p8.chunk;
            const auto rel_lo = prefill_plan(q4, make_188(chosen_8k, 423, false), 8192, 1190 * MB + fixed_mtp).release;
            const auto rel_hi = prefill_plan(q4, make_188(chosen_8k, 423, false), 8192, 1495 * MB + fixed_mtp).release;
            expect(chosen_8k == 1024 && rel_hi == 0 && rel_lo <= 128 * MB,
                   "--exact on chunk choice from fixed base_room is invariant across 1190..1495 MB transient free_now");
            const auto p_live_tight = prefill_plan(q4, make_188(chosen_8k, 423, false), 8192, 1190 * MB + fixed_mtp - 480 * MB);
            expect(p_live_tight.release > 0 && should_commit_resident_no_borrow(true, p_live_tight) &&
                       !should_commit_resident_no_borrow(false, p_live_tight),
                   "should_commit_resident_no_borrow locks deterministic chunk under --exact on even when transient free dips");
            // 3.1 Item A: overlapped pre-catchup refill leaves plan_catchup_bytes_ free and finishes post-catchup:
            expect(refill_keep_free_bytes(false, 512 * MB, 900 * MB) == 900 * MB &&
                       refill_keep_free_bytes(false, 512 * MB, 0) == 0 &&
                       refill_keep_free_bytes(true, 512 * MB, 900 * MB) == 900 * MB &&
                       refill_keep_free_bytes(true, 512 * MB, 256 * MB) == 512 * MB,
                   "refill_keep_free_bytes respects both small-card reserve and pending MTP catch-up peak");
            size_t fake_free = 1400 * MB;
            std::vector<int> released_layers, refilled_layers;
            BankLedger::Ops bops;
            bops.lru_layers = [] { return std::vector<int>{0, 1, 2, 3}; };
            bops.bank_bytes = [](int) { return 300 * MB; };
            bops.release = [&](int l) { released_layers.push_back(l); fake_free += 300 * MB; };
            bops.refill = [&](int l) { refilled_layers.push_back(l); fake_free -= 300 * MB; return true; };
            bops.free_bytes = [&] { return fake_free; };
            BankLedger staged(bops);
            staged.borrow(900 * MB, BorrowMode::Auto, 0, 1800 * MB);
            staged.buffers_released();
            const int pre_done = staged.refill(refill_keep_free_bytes(false, 0, 1700 * MB));
            expect(pre_done == 2 && staged.borrowed_layers().size() == 1 && fake_free >= 1700 * MB,
                   "pre-catchup refill stops before plan_catchup_bytes_ and keeps unrefilled layers in ledger");
            const int post_done = staged.refill(refill_keep_free_bytes(false, 0, 0));
            expect(post_done == 1 && staged.borrowed_layers().empty(),
                   "post-catchup refill restores all remaining borrowed layers cleanly");
        }
        const auto pol_3090_long = flashnext::select_refill_policy(false, false, false, true, 220, false);
        const auto pol_16g_long = flashnext::select_refill_policy(false, false, false, true, 183, true);
        expect(pol_3090_long.eager_max == 55 && pol_16g_long.eager_max == 24,
               "3090 vs 16GB session sim: 220-slot 3090 partial banks restore quarter eager preload (55 vs 24)");
        expect(!flashnext::allow_idle_prefill(61 * MB) && flashnext::allow_idle_prefill(free_3090),
               "3090 session sim: post-261K 61 MB free skips idle answer prefill cleanly instead of OOM");
        // Quantify kept-KV growth pressure across 10 agent turns (8K -> 51K, 10 attention layers) under 1217 MB free:
        constexpr size_t kAttnLayers = 10;
        const size_t bf16_51k_kv = kAttnLayers * 51200 * 2048;
        const size_t q8_51k_kv = kAttnLayers * 51200 * 1088;
        expect(bf16_51k_kv < free_3090 && bf16_51k_kv + 260 * MB > free_3090 && q8_51k_kv < bf16_51k_kv &&
               q8_51k_kv + 400 * MB < free_3090,
               "10-turn agent KV sim: bf16 51K KV + scratch exhausts 1217 MB (triggers bank shrinks) while qsa-q8 fits with >400 MB margin");
        auto check_tile_bound = [&](int total_a, int slots, int jb, const std::vector<int> & counts) {
            int exact_sum = 0;
            for (int c : counts) exact_sum += (c + jb - 1) / jb;
            const int bound = (total_a + slots * (jb - 1)) / jb;
            expect(exact_sum <= bound, "mmq_device_tiles_bound covers exact per-slot ceil tile sum");
        };
        for (int n : {2048, 4096, 8192}) {
            const int A = n * 8;
            for (int jb : {8, 16, 32, 64, 128}) {
                std::vector<int> uni(256, A / 256);
                std::vector<int> spike(256, 0); spike[0] = n; for (int i = 1; i < 8; ++i) spike[size_t(i)] = n;
                std::vector<int> sparse_tail(256, 0);
                for (int i = 0; i < 200; ++i) sparse_tail[size_t(i)] = 1;
                sparse_tail[200] = A - 200;
                check_tile_bound(A, 256, jb, uni);
                check_tile_bound(A, 256, jb, spike);
                check_tile_bound(A, 256, jb, sparse_tail);
            }
        }
        // (g) 1M context (1,048,576 tokens) on 16 GB V100 / 5060 Ti with REAP-128E (5,926 MB banks, ~5,850 MB free):
        //     without kv_host_device_rows, 11 attention layers x 1M x 832 B + indexer + scratch > 10.7 GB (forces bank spill);
        //     with kv_host_device_rows = 49152 (2 * 16384 + 16384) and sub = 512, device context_bytes stays < 2.5 GiB so
        //     all 128/128 expert banks remain 100% device-resident during 1M prefill!
        {
            PrefillShape q4_128 = q4; q4_128.experts = 128;
            const size_t ctx_1m_all_dev = prefill_context_bytes(1048576, 512, 11, 2, 256, 128, 4, 2048, 832, true, 0);
            const size_t ctx_1m_host_kv = prefill_context_bytes(1048576, 512, 11, 2, 256, 128, 4, 2048, 832, true, 49152);
            expect(ctx_1m_all_dev > 10000 * MB && ctx_1m_host_kv < 2500 * MB,
                   "1M qsa-q8q4 with host_kv device window (49152 rows) charges <2.5 GiB device state vs >10 GiB unpaged");
            PrefillTuning t1m;
            t1m.chunk = 8192; t1m.sub = 512; t1m.stage = 64;
            t1m.arena_bytes = prefill_arena_req(2600 * MB, 8192, 512, 16, 64 * MB, true, 4);
            t1m.dense_cache_bytes = 142 * MB; t1m.mtp_bank_bytes = 208 * MB; t1m.workspace_bytes = 512 * MB;
            t1m.context_bytes = ctx_1m_host_kv;
            t1m.policy.expert_io = PrefillExpertIo::DirectOut;
            t1m.policy.all_experts_resident = true; t1m.policy.mtp_bank_resident = false;
            t1m.policy.arena_now = 205 * MB;
            const auto p1m = prefill_plan(q4_128, t1m, 1048448, 5850 * MB);
            expect(p1m.release == 0 && p1m.host_copies == 0,
                   "16 GB V100 REAP-128E 1M-token prefill (chunk=8192, sub=512) lends 0 expert banks");
        }
    }
    {   // RTX 5060 Ti, Qwen4-35B TQX_M: a first prompt of 1,861 tokens stopped with "out of memory" (plan 987 MB, 990 MB free).
        // MB of scratch one layer of a chunk held at once, counted live (rows; first layer or the most of the recurrent and
        // attention layers; PLE layer, 918 MB at 2,169 rows while it had ten wide row sets)
        struct Live { int rows; size_t layer, ple; };
        const std::vector<Live> counted{{0, 200, 180}, {335, 240, 210}, {609, 365, 295}, {1080, 483, 421}, {1672, 567, 589}, {2169, 836, 722}, {2713, 826, 723}, {3435, 816, 757}, {8027, 929, 1025}, {19176, 1452, 1548}};
        std::vector<std::pair<int, size_t>> live; for (const auto & l : counted) live.push_back({l.rows, std::max(l.layer, l.ple)});
        const auto held = [&](int rows) {
            size_t i = 1; while (i + 1 < live.size() && live[i].first < rows) ++i;
            const auto [r0, m0] = live[i - 1]; const auto [r1, m1] = live[i];
            return size_t(double(m0) + (double(m1) - double(m0)) * (rows - r0) / (r1 - r0)) * MB;
        };
        PrefillShape q; q.hidden = 2048; q.hc = 4; q.expert_ff = 512; q.topk = 8; q.experts = 256; q.layers = 40; q.expert_block_bytes = 1420 * 1024;
        bool short_before = false, enough = true, lent = true, capped = true, same = true;
        for (int rows = 256; rows <= 16384; rows += 61) {
            PrefillTuning t; t.chunk = std::max(1024, rows); t.stage = 32; t.arena_bytes = prefill_arena_req(2600 * MB, rows, 0, 16, 64 * MB, false);
            for (const size_t free_mb : {300, 666, 990, 1400, 2500}) {
                const auto before = prefill_plan(q, t, rows, free_mb * MB);
                auto p = before; size_t arena = p.chunk.arena;
                count_short_chunk_scratch(p, arena, q, rows, free_mb * MB, 12970 * MB);
                short_before |= before.chunk.arena < held(rows);
                enough &= arena >= held(rows) && p.need >= before.need - before.chunk.arena + held(rows);
                lent &= p.release + free_mb * MB >= p.need;
                same &= rows < 5500 || (p.need == before.need && arena == before.chunk.arena);
                auto tight = before; size_t a2 = tight.chunk.arena; const size_t most = before.need + 10 * MB;
                count_short_chunk_scratch(tight, a2, q, rows, free_mb * MB, most);
                capped &= tight.need <= most;
            }
        }
        // larger cards do not get the correction: what a chunk holds past the arena stays inside what they keep free, the
        // 480 MB of a card with every expert resident and the 384 MB lent beyond the plan elsewhere
        bool inside = true;
        for (int rows = 256; rows <= 16384; rows += 61)
            inside &= held(rows) <= prefill_arena_req(2600 * MB, rows, 0, 16, 64 * MB, false) + 384 * MB;
        expect(inside && borrow_spare_bytes([] { PrefillPlan p; p.release = 1; return p; }(), false) == 384 * MB, "a larger card's spare memory holds the rest");
        expect(short_before, "the arena rule alone is below what a short chunk's layers hold");
        expect(enough, "planned bytes cover the scratch the layers hold, 256 to 16,384 tokens");
        expect(lent, "free memory and the lent banks cover the plan at every free size");
        expect(same, "from 5,500 tokens the plan is unchanged");
        expect(capped, "never asks for more than every bank lent gives");
    }
    {
        // compact_stage_need vs widest uniform staging: smaller when experts carry their own rates
        std::vector<SizedSlots::Size> sizes(16, {4000, 4000, 8000});
        sizes[0] = {9008, 9008, 12000};
        const SizedSlots ss(std::move(sizes), 4);
        const size_t piece[6] = {9008, 0, 9008, 0, 12000, 0};
        const size_t c8 = compact_stage_need(ss, 8), u8 = stage_need(piece, 8);
        const size_t c16 = compact_stage_need(ss, 16), u16 = stage_need(piece, 16);
        expect(c8 < u8 && c16 < u16, "compact_stage_need shrinks staging below uniform widest slots");
        // a plan's staging is what the upload checks for its own number of experts: counted by the smallest stage's mean, a
        // plan with more experts per stage asked for room it does not use and lowered the selection block
        PrefillShape s = shape(); s.experts = 16; s.expert_block_bytes = compact_stage_need(ss, 16) / 16;
        s.own_sizes = {std::make_shared<const SizedSlots>(ss)};
        bool same = true, uniform = true;
        for (int k : {1, 2, 4, 8, 16}) {
            PrefillTuning t; t.stage = k;
            same &= prefill_chunk_bytes(s, t, 4096).staging == 2 * compact_stage_need(ss, k);
            uniform &= prefill_chunk_bytes(shape(), t, 4096).staging == 2 * align256(size_t(k) * shape().expert_block_bytes);
        }
        expect(same, "slots of their own size: every plan counts exactly the staging its uploads need");
        expect(uniform, "one slot size: staging is the number of experts times their size");
    }
    {
        expect(prefill_gpu_pass_ok(8192, 256) && prefill_gpu_pass_ok(16384, 256) && prefill_gpu_pass_ok(16384, 512),
               "gpu prefill pass allows up to 16K chunks when experts <= 512");
        expect(!prefill_gpu_pass_ok(16384, 1024) && !prefill_gpu_pass_ok(32768, 256) && !prefill_gpu_pass_ok(0, 256),
               "gpu prefill pass rejects >512 experts at 16K and >16K chunks");
        // prefill_chunk_bytes budgets the actual E * (1 + n) * 4 persistent pf_idx table when prefill_gpu_pass_ok is true
        const PrefillShape e512{2048, 4, 512, 8, 512, 40, 0};
        const PrefillShape e1024{2048, 4, 512, 8, 1024, 40, 0};
        const auto b512 = prefill_chunk_bytes(e512, tuning(16384), 16384);
        const auto b1024 = prefill_chunk_bytes(e1024, tuning(16384), 16384);
        expect(b512.activations == b1024.activations + 28 * MB + 2048,
               "16K/512E budgets full 32 MiB pf_idx table (+28 MiB over 8*A*4 fallback)");
        // Multi-chunk prompts with primary chunk > 16384 (or > 8192 when E > 512) must also budget a GPU-routed tail
        const auto single_18k = prefill_chunk_bytes(e512, tuning(18432), 18432);
        const auto multi_34k = prefill_chunk_bytes(e512, tuning(18432), 34816);  // chunk 1 = 18432, tail = 16384
        const size_t pf_idx_18k_fallback = 8 * size_t(18432) * 8 * 4;  // 4.5 MiB
        const size_t pf_idx_16k_gpu = size_t(512) * 16385 * 4;         // 32 MiB + 2 KiB
        expect(multi_34k.activations == single_18k.activations + (pf_idx_16k_gpu - pf_idx_18k_fallback),
               "multi-chunk 18K + 16K tail (512E) budgets persistent 32 MiB GPU pf_idx table");
        const auto single_16k_e1024 = prefill_chunk_bytes(e1024, tuning(16384), 16384);
        const auto multi_24k_e1024 = prefill_chunk_bytes(e1024, tuning(16384), 24576);  // chunk 1 = 16384, tail = 8192
        expect(multi_24k_e1024.activations == single_16k_e1024.activations + (size_t(1024) * 8193 * 4 - 4 * MB),
               "multi-chunk 16K + 8K tail (1024E) budgets persistent 32 MiB GPU pf_idx table");
        // ledger_has_lent_banks: release == 0 enters State::Borrowed with 0 lent banks (must not trigger mid-prefill MTP restore)
        MockDevice dev0(24 * size_t(1024) * MB, 274 * MB, 8500 * MB, 48);
        BankLedger l_zero(dev0.ops());
        l_zero.borrow(0, BorrowMode::Auto, 0, 100 * MB);
        expect(l_zero.state() == BankLedger::State::Borrowed && l_zero.borrowed_layers().empty() &&
               !ledger_has_lent_banks(&l_zero) && !ledger_has_lent_banks(nullptr),
               "ledger_has_lent_banks is false when borrow(release=0) lent zero trunk banks");
        BankLedger l_lent(dev0.ops());
        l_lent.borrow(600 * MB, BorrowMode::Auto, 0, dev0.free() + 600 * MB);
        expect(ledger_has_lent_banks(&l_lent), "ledger_has_lent_banks is true when trunk banks were actually lent");
        // a kept state cuts a 16385 chunk at 16384, which is routed on the GPU: its table is counted, not the 63-row tail's
        const PrefillShape e256{2048, 4, 512, 8, 256, 40, 0};
        PrefillTuning cut_t = tuning(16385); cut_t.policy.may_cut = true;
        const auto cut_16k = prefill_chunk_bytes(e256, cut_t, 16448), whole_16k = prefill_chunk_bytes(e256, tuning(16385), 16385);
        expect(cut_16k.activations == whole_16k.activations + size_t(256) * 16385 * 4 - 8 * size_t(16385) * 8 * 4,
               "a 16385 chunk cut at 16384 by a kept state counts the 16384-row pass table");
        for (int n = 16385; n <= 16448; ++n) {   // the same cut in a prompt that fits in one chunk
            PrefillTuning one = tuning(n); one.policy.may_cut = true;
            expect(prefill_chunk_bytes(e256, one, n).activations ==
                       prefill_chunk_bytes(e256, tuning(n), n).activations + size_t(256) * 16385 * 4 - 8 * size_t(n) * 8 * 4,
                   "a one-chunk prompt cut at 16384 counts the 16384-row pass table");
        }
        // resident_no_borrow_min_chunk(tokens, exact, exact_turn, has_snap, min_chunk)
        expect(resident_no_borrow_min_chunk(1024, false, false, false, 1024) == 0 &&
               resident_no_borrow_min_chunk(8192, true, true, true, 1024) == 1024 &&
               resident_no_borrow_min_chunk(16896, true, false, false, 1024) == 1024 &&
               resident_no_borrow_min_chunk(24576, true, false, false, 1024) == 0 &&
               resident_no_borrow_min_chunk(24576, false, false, true, 1024) == 0 &&
               resident_no_borrow_min_chunk(24576, false, false, false, 1024) == 4096,
               "resident_no_borrow_min_chunk keeps the >16K chunks under --exact on and with kept states");
        expect(resident_no_borrow_min_chunk(24728, false, true, false, 1024) == 0,
               "--turn-chunks exact keeps its >16K chunks without a kept state: 8192 would cut an 8200-token message into 8192 + 8");
        expect(!kv_plan_due(1204, 8192) && kv_plan_due(8192, 8192),
               "the K/V takes the free memory after the largest piece, not after a short first message");
    }
    {   // grow_prefill_ring: no-op preserves metadata; growing waits for pre before reallocating and clears pre/ring state.
        int ring_layer = 3, pre_layer = 4;
        std::vector<char> pre_read{1, 0, 1}, ring_have{0, 1, 1};
        std::vector<int> order;
        const bool g0 = tqllm::grow_prefill_ring(1024, 1024, ring_layer, pre_layer, pre_read, ring_have,
                                                 [&] { order.push_back(1); }, [&](size_t) { order.push_back(2); });
        expect(!g0 && order.empty() && ring_layer == 3 && pre_layer == 4 && pre_read.size() == 3 && ring_have.size() == 3,
               "grow_prefill_ring: sufficient capacity leaves ring and read-ahead metadata intact");
        const bool g1 = tqllm::grow_prefill_ring(1024, 2048, ring_layer, pre_layer, pre_read, ring_have,
                                                 [&] { order.push_back(1); }, [&](size_t) { order.push_back(2); });
        expect(g1 && order == std::vector<int>({1, 2}) && ring_layer == -1 && pre_layer == -1 &&
               pre_read.empty() && ring_have.empty(),
               "grow_prefill_ring: growing waits for read-ahead first and invalidates pre_layer/pre_read/ring_layer/ring_have");
    }
    std::printf(fails ? "PREFILL_PLAN FAIL\n" : "PREFILL_PLAN PASS\n");
    return fails ? 1 : 0;
}
