#include <algorithm>
#include <array>
// Flash-Next decode rules (no CUDA): the F39 verify path choice, the F38 slots=auto keep, the adaptive draft stop.
#include "models/qwen/qwen4exp/reply_step.hpp"
#include "models/qwen/qwen4exp/decode_rules.hpp"
#include "models/qwen/qwen4exp/fn_kv_select.hpp"
#include "models/qwen/qwen4exp/memory_plan.hpp"
#include "models/qwen/qwen4exp/prefill_plan.hpp"
#include "experts/packed_span.hpp"
#include "core/device_free.hpp"
#include <cstdio>
#include <memory>
#include <new>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

using namespace tqllm::flashnext;
static int failures = 0;
static FnAutoKvChoice sel_builtin_auto_kv(size_t hr, size_t nb, size_t n8, size_t n4, bool sc = false, int ctx = 131072, bool all_fit = true, bool bfw = false, bool ex = false, size_t hc = ~size_t(0)) {
    static const tqllm::KvFormatInfo d_bf16{"bf16", kFnBf16Codecs, tqllm::KvLossKind::Lossless, {true}, {{tqllm::KvModelFamily::Qwen4, true, 0}}};
    static const tqllm::KvFormatInfo d_q8{"qsa-q8", kFnQ8Codecs, tqllm::KvLossKind::Measured, {true}, {{tqllm::KvModelFamily::Qwen4, true, 1}}};
    static const tqllm::KvFormatInfo d_q8q4{"qsa-q8q4", kFnQ8Q4Codecs, tqllm::KvLossKind::Measured, {true}, {{tqllm::KvModelFamily::Qwen4, true, 2}}};
    return fn_select_auto_kv({{&d_bf16, nb, true}, {&d_q8, n8, true}, {&d_q8q4, n4, true}}, {hr, hc, sc, ctx, all_fit, bfw, ex, false, tqllm::KvModelFamily::Qwen4});
}
static bool is_auto_kv_pick(const FnAutoKvChoice & c, const char * nm, bool borrow = false) { return c.info && c.info->name == nm && c.borrow_banks == borrow; }
static void check(bool ok, const std::string & what) { if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++failures; } }
int test_decode_rules_kv_keep();

int main() {
    {   // the tiled expert layout only where its kernels exist: a V100 (no mma m16n8) keeps plain rows
        check(!tqllm::flashnext::tile_expert_banks(false), "no tiled expert banks below sm_80");
        check(tqllm::flashnext::tile_expert_banks(true), "tiled expert banks on sm_80+");
    }
    {  // --split layer, np > 1: every rank must pick the same draft count (11-30 "the ranks diverged" at np 8)
        const std::vector<int> per_rank{86, 122};  // rank 0's layers' smallest bank, rank 1's
        const int alone0 = batch_drafts(2, 6, 8, per_rank[0], 512), alone1 = batch_drafts(2, 6, 8, per_rank[1], 512);
        check(alone0 != alone1, "split: each rank's own banks alone give different draft counts (the failure this guards)");
        const int agreed = split_batch_drafts(2, 6, 8, per_rank, 512);
        check(agreed == alone0 && agreed == split_batch_drafts(2, 6, 8, {122, 86}, 512),
              "split: every rank takes the smallest bank over all ranks, in any rank order");
        check(split_batch_drafts(8, 4, 10, {150}, 512) == batch_drafts(8, 4, 10, 150, 512), "one rank: as batch_drafts");
    }
    {   // --split layer, np > 1 batched DFlash2: two ranks with 256 and 162 slots must draft the same count
        const int alone0 = dflash_batch_drafts(4, 7, 256 < 256), alone1 = dflash_batch_drafts(4, 7, 162 < 256);
        check(alone0 != alone1, "split DFlash2: each rank's own slots alone diverge (256 -> 3 vs 162 -> 2)");
        const int agreed0 = split_dflash_batch_drafts(4, 7, {256, 162}, 256);
        const int agreed1 = split_dflash_batch_drafts(4, 7, {162, 256}, 256);
        check(agreed0 == agreed1 && agreed0 == alone1 && agreed0 == 2,
              "split DFlash2: two ranks with 256 and 162 slots agree on 2 drafts in any rank order");
        check(split_dflash_batch_drafts(4, 7, {256, 256}, 256) == 3 &&
              split_dflash_batch_drafts(4, 7, {162}, 256) == 2 &&
              split_dflash_batch_drafts(4, 7, {256}, 256) == 3,
              "split DFlash2: both resident keep 3 drafts; single rank matches dflash_batch_drafts");
    }
    {  // an MTP GGUF's copies of trunk tensors (Qwen4: token_embd / output): skipped when identical, refused when they differ
        check(mtp_copy_of_trunk(30, {2048, 248320}, 30, {2048, 248320}), "mtp copy: same type and shape -> the trunk's serves");
        check(!mtp_copy_of_trunk(30, {2048, 248320}, 8, {2048, 248320}), "mtp copy: another type is refused");
        check(!mtp_copy_of_trunk(30, {2048, 248320}, 30, {2048, 1000}), "mtp copy: another shape is refused");
    }
    {  // --split layer admission: rank 1 short of K/V memory while rank 0 has room (11-30) -> every rank refuses
        check(!split_admit({1, 0}) && !split_admit({0, 1}), "split: refused on every rank when any rank has no room");
        check(split_admit({1, 1}) && split_admit({1}) && !split_admit({0}), "split: admitted when every rank has room; one rank as before");
    }
    const int topk = 10, slots = 150;
    // F39: np 4 verify = 4 sequences x 4 rows; 160 assignments over 60 distinct experts (sequences share experts)
    std::vector<int> routed;
    for (int row = 0; row < 16; ++row) for (int k = 0; k < topk; ++k) routed.push_back((row * 7 + k * 13) % 60);
    check(!layer_takes_waves(routed, 16, topk, slots, true), "np 4 verify block whose distinct experts fit takes the split path");
    check(layer_takes_waves(routed, 16, topk, slots, true, true), "old rule: the same block takes waves (the F39 divergence)");
    // one sequence's block never reaches the waves rule
    std::vector<int> one(routed.begin(), routed.begin() + 4 * topk);
    check(!layer_takes_waves(one, 4, topk, slots, true) && !layer_takes_waves(one, 4, topk, slots, true, true), "np 1 verify block: split either way");
    // more distinct experts than slots: waves are needed
    std::vector<int> wide; for (int i = 0; i < 160; ++i) wide.push_back(i);
    check(layer_takes_waves(wide, 16, topk, slots, true), "verify block with more distinct experts than slots takes waves");
    // prompt chunks always take waves
    check(layer_takes_waves(one, 4, topk, slots, false), "prompt chunk (spec off) takes waves");
    check(!layer_takes_waves({1}, 1, topk, slots, false), "single-token step takes the split path");

    // G2: decode graphs are per model (owner id), not per address
    {
        GraphWarmup w;
        alignas(8) unsigned char storage[64];
        struct Model { uint64_t owner = next_graph_owner(); };
        auto * a = new (storage) Model;
        const uint64_t first = a->owner;
        check(!w.capture(a->owner, 3, 4, false) && !w.capture(a->owner, 3, 4, false) && w.capture(a->owner, 3, 4, false), "calls 1-2 run plain, call 3 is captured");
        w.forget(a->owner); a->~Model();
        auto * b = new (storage) Model;  // the next request's model at the same address
        check(b->owner != first, "a model built at a finished model's address gets its own owner id");
        check(!w.capture(b->owner, 3, 4, false), "its first call runs plain (it inherits no warm-up calls)");
        check(w.size() == 1, "the finished model's warm-up entries are gone");
        check(!w.capture(b->owner, 3, 4, true) && !w.capture(b->owner, 3, 4, false) && w.capture(b->owner, 3, 4, false), "a plain call (failed capture) starts the count over");
        b->~Model();
    }
    // F38: the keep grows with every sequence
    const size_t state = size_t(900) << 20, reserve = size_t(1200) << 20;
    check(auto_keep_bytes(4, state, reserve) - auto_keep_bytes(2, state, reserve) == 2 * state,
          "slots=auto keeps each extra sequence's state (its working buffers are in the measured state)");
    // 3090 np 8 (11-03): measured state 286 MB, reserve 512 MB: kept 4562 MB and 2.9 GB stayed idle with all 8 decoding
    check(auto_keep_bytes(8, size_t(286) << 20, size_t(512) << 20) == size_t(7 * 286 + 512 + 256) << 20,
          "np 8 keeps seven states, the reserve and one working room");
    check(auto_keep_bytes(1, state, reserve) == reserve + (size_t(256) << 20), "one sequence keeps the reserve only (long prompts borrow banks)");
    check(auto_keep_bytes(2, state, reserve) >= state + reserve, "several sequences keep every state beyond the warm-up's");
    // 3090 np 2 (11-02): measured state 1212 MB, reserve 512 MB: kept 3448 MB and 3.35 GB stayed idle with both decoding
    check(auto_keep_bytes(2, size_t(1212) << 20, size_t(512) << 20) == size_t(1212 + 512 + 256) << 20,
          "np 2 keeps one extra sequence's state (the warm-up holds the first while the banks are sized)");

    // prefetch at np > 1 (11-03): a batched block of np sequences x 4 rows predicts like one sequence's 4 rows
    check(predicts(4, 4, 1), "np 1: a 4-row verify block prefetches");
    check(predicts(8, 4, 2), "np 2: two 4-row blocks in one step prefetch");
    check(predicts(32, 4, 8), "np 8: eight 4-row blocks prefetch");
    check(!predicts(1024, 4, 1), "a prompt chunk does not");
    check(prefetch_ranks(1).last == 6 && prefetch_ranks(2).last == 3 && prefetch_ranks(4).last == 3, "np > 1 prefetches each token's 3 best only");
    check(next_cpu_budget(4, true, 0, 4 * 2) == 5 && next_cpu_budget(4, true, 0) == 4, "np 2: the CPU miss budget may grow past one sequence's 4");

    // K/V mapping (3090 np 2, 11-03): np sequences at context C / np must map no more K/V than one sequence at C (the
    // same positions); a fixed 32 MB page made every sequence map 26 x 32 MB whatever its context (832 MB at 4K)
    {
        const size_t MB = size_t(1) << 20, g = 2 * MB, row = 1024;  // Flash-Next: 2 KV heads x 256 x BF16 per position
        const int buffers = 26;                                      // 12 attention layers + MTP, K and V each
        auto span = [&](size_t n, size_t page) { return (n + page - 1) / page * page; };
        auto seq_bytes = [&](int ctx, bool old_rule) {
            const size_t n = size_t(ctx) * row;
            const size_t page = old_rule ? std::max(g, (size_t(32) << 20) / g * g) : kv_page_bytes(n, g);
            return size_t(buffers) * span(n, page);
        };
        for (int C : {32768, 65536, 131072})
            for (int np : {2, 4, 8}) {
                const size_t one = seq_bytes(C, false), many = size_t(np) * seq_bytes(C / np, false);
                check(many <= one + size_t(np * buffers) * g, "np sequences at C / np map no more K/V than one at C (+1 granule per buffer)");
            }
        check(8 * seq_bytes(65536 / 8, true) > 2 * seq_bytes(65536, true), "the old 32 MB page: np 8 at 8K mapped over twice one 64K sequence");
        check(seq_bytes(4096, false) == size_t(buffers) * 4 * MB, "a 4K sequence maps 4 MB per buffer, not 32");
        check(kv_page_bytes(1, g) == g && kv_page_bytes(5 * MB, 0) == 5 * MB, "a granule at least; no VMM granule: the buffer itself");
        // 3090 VRAM account 11-19: a 32K request's K/V (36,864 rows: prompt + max tokens + the next turn's room) mapped
        // 2 x 32 MB per buffer, 1664 MB for 936 MB of rows; 2 MB pages map the rows rounded to 2K positions
        const size_t n32 = size_t(36864) * row;
        check(span(n32, kv_page_bytes(n32, g)) == n32, "a 32K request maps its 36 MB per buffer, not 64");
        check(size_t(buffers) * span(n32, kv_page_bytes(n32, g)) <= size_t(936) * MB, "26 buffers: 936 MB at 32K (was 1664)");
        for (size_t n : {size_t(1), 5 * MB, n32, size_t(131072) * row, size_t(262144) * row + 1})
            check(span(n, kv_page_bytes(n, g)) - n < g, "never a page past the buffer's last granule");
        // after a long prompt (kv_to_host): pages wholly older than the newest 32K rows go to host, the device keeps
        // 32K .. 34K rows of each buffer (32 MB pages kept 32K .. 64K: 1792 MB of K/V at 128K for a 32K window)
        const size_t per = kv_page_bytes(size_t(128000) * row, g) / row, len = 123254, keep = 32768;
        const size_t front = kv_host_front(len, keep, per);
        check(per == 2048 && len - front * per >= keep && len - front * per < keep + per, "128K: the device keeps 32K .. 34K rows");
        check(kv_host_front(len, keep, 32768) == 2 && len - 2 * 32768 > 57000, "the old 32 MB page kept 57K of 123K rows on the device");
        check(kv_host_front(20000, keep, per) == 0 && kv_host_front(len, keep, 0) == 0, "shorter than the window: nothing moves");
        check(kv_host_keep(32768, 1) == 32768 && kv_host_keep(32768, 2) == 65536 && kv_host_keep(32768, 0) == 32768
              && kv_host_moves(67601, 32768, 1) && !kv_host_moves(67601, 32768, 2) && !kv_host_moves(122683, 32768, 2) && kv_host_moves(140000, 32768, 2),
              "--split layer over 2 cards keeps twice the rows: nothing moves up to 128K");
    }
    // issue 186: a kept 57K conversation stays whole on the device under the default window, but moves under the kept-slot window
    check(!kv_host_moves(57000, 32768, 1) && kv_host_moves(57000, kKeptKvKeepRows, 1) && kv_host_front(57000, kKeptKvKeepRows, 256) > 0,
          "a kept conversation under 2 x 32768 rows moves its old pages when a request is short of memory");
    // sm_70 with TQFN_KV_HOST_KEEP=262144 (slow-PCIe setups): a 131072-row slot's buffers still get VMM pages, so a kept
    // conversation can move; a short context (16K rows) still gets plain buffers; sm_80+ always gets them
    check(!kv_host_moves(131072, 262144, 1) && kv_vmm_pages(false, 131072, 262144, 1, true) && !kv_vmm_pages(false, 16384, 262144, 1, true) &&
              kv_vmm_pages(true, 16384, 262144, 1, true) && kv_vmm_pages(false, 131072, 16384, 1, true),
          "VMM pages for kept-conversation moves on sm_70 even with the host keep raised past the context");
    // np 1 or the prompt cache off: nothing else can be kept, so sm_70 keeps its plain buffers (the Volta default)
    check(!kv_vmm_pages(false, 131072, 262144, 1, false) && kv_vmm_pages(false, 131072, 16384, 1, false) && kv_vmm_pages(true, 131072, 262144, 1, false),
          "sm_70 without another keepable slot: plain buffers unless its own window moves");
    {   // --split layer rank 1 owns layers 20..39: only those must be full; a rank with no layers is not "resident"
        auto owns = [](int l) { return l >= 20; };
        check(own_layers_resident(40, owns, [](int l) { return l >= 20; }) && !own_layers_resident(40, owns, [](int l) { return l != 30; }) &&
                  own_layers_resident(40, owns, [](int l) { return l >= 10; }) && !own_layers_resident(40, [](int) { return false; }, [](int) { return true; }) &&
                  own_layers_resident(40, [](int) { return true; }, [](int) { return true; }),
              "experts resident on the layers a rank runs");
        // #214 review: staging is dropped only when no bank is lent whatever the fit
        check(plan_lends_no_bank(false, true, 0, true, true) && !plan_lends_no_bank(false, true, 1, false, false),
              "--prefill-borrow 0 lends nothing; --prefill-borrow 1 lends a bank even when the plan fits");
        check(plan_lends_no_bank(true, false, 0, false, true) && plan_lends_no_bank(true, false, 0, true, false) &&
                  !plan_lends_no_bank(true, false, 0, true, true) && !plan_lends_no_bank(false, false, 0, false, false),
              "auto lends nothing unless a small card's multi-chunk prompt lends every bank; all always lends");
    }
    {   // #215: the general plan's admit check on small sm_70 cards counts the sized plan's workspace, not the chunk choice's
        // 1024 MB; the >128K margin already in the planned figure stays
        const size_t MB = size_t(1) << 20;
        check(admit_workspace(1024 * MB, 1024 * MB, 512 * MB) == 512 * MB && admit_workspace(1472 * MB, 1024 * MB, 512 * MB) == 960 * MB &&
                  admit_workspace(512 * MB, 512 * MB, 320 * MB) == 320 * MB && admit_workspace(2024 * MB, 2024 * MB, 2024 * MB) == 2024 * MB,
              "general prefill plan admit workspace: sm_70 small card 512 MB with QSA, the >128K margin kept, other cards unchanged");
    }
    // batched steps at high np (3090, 11-03): fewer drafts per slot instead of one slot at a time
    check(batch_drafts(2, 3, 10, 145, 512) == 3, "np 2, 145 slots: 8 rows x 10 fit, full drafts");
    check(batch_drafts(4, 3, 10, 114, 512) == 1, "np 4, 114 slots: 2 rows per slot (80 routed) fit, 4 would not (160)");
    check(batch_drafts(8, 3, 10, 120, 512) == 0, "np 8, 120 slots: one token per slot (80 routed) batched");
    check(batch_drafts(8, 3, 10, 51, 512) == -1, "np 8, 51 slots: not even one token per slot fits: one at a time");
    // np 8 (3090, 11-03): 122 slots on average but 86 in the smallest layer; sized by the average, 6 slots x 3 rows routed up
    // to 180 experts there: waves path, 1-2 of 8 answers differed from np 1
    check(batch_drafts(6, 3, 10, 86, 512) == 0 && 6 * (0 + 1) * 10 <= 86, "np 6, smallest layer 86: one token per slot");
    check(batch_drafts(8, 3, 10, 86, 512) == 0, "np 8, smallest layer 86: 80 routed fit");
    check(batch_drafts(4, 3, 10, 0, 512) == -1, "a lent bank (0 slots): one slot at a time");
    // 4+ sequences: at most 2 drafts each (GB10 np 8, 11-11: 2 drafts +3..6 % over 3, texts = np 1)
    check(batch_drafts(8, 5, 10, 512, 512) == 5, "every expert resident (GB10), 8 sequences: 5 drafts");
    check(batch_drafts(16, 7, 10, 512, 512) == 7, "16 sequences: 7 drafts (128 rows within 512)");
    check(batch_drafts(4, 3, 10, 512, 512) == 3 && batch_drafts(3, 3, 10, 512, 512) == 3, "up to 4 sequences keep their drafts");
    check(batch_drafts(64, 7, 8, 512, 512) == 7 && batch_drafts(128, 7, 8, 512, 512) == 3,
          "every expert resident (GB10), 64-128 sequences: drafts fill up to kBatchRowsMax");
    check(batch_drafts(33, 7, 8, 300, 512) == 0 && batch_drafts(64, 7, 8, 512, 1024) == 0,
          "not resident, 33+ sequences: plain batched decode (0 drafts)");
    check(batch_drafts(2, 3, 10, 512, 512) == 3, "2 sequences keep their drafts");
    check(batch_drafts(1, 3, 10, 10, 512) == 3, "one sequence: its own drafts");
    check(dflash_batch_drafts(1, 7) == 7 && dflash_batch_drafts(2, 7) == 7 &&
          dflash_batch_drafts(3, 7) == 4 && dflash_batch_drafts(4, 7) == 3 &&
          dflash_batch_drafts(5, 7) == 2 && dflash_batch_drafts(4, 1) == 1 &&
          dflash_batch_drafts(1, 7, true) == 7 && dflash_batch_drafts(2, 7, true) == 5 &&
          dflash_batch_drafts(3, 7, true) == 3 && dflash_batch_drafts(4, 7, true) == 2 &&
          dflash_batch_drafts(5, 7, true) == 1,
          "batched DFlash2 scales draft count up to 16 rows resident (12 partial) while keeping 7 solo");
    check(batched_dflash_fits_after_banks(3005, 1052, 352, 584) &&
          !batched_dflash_fits_after_banks(2701, 1646, 576, 628) &&
          batched_dflash_fits_after_banks(864, 864, 352, 584, true) &&
          !batched_dflash_fits_after_banks(863, 864, 352, 584, true),
          "batched DFlash2 stays on when post-bank free VRAM covers keep + arena + drafter (or small-card keep)");
    check(dflash_multi_verify_slots(4, 8, true) == verify_slot_min(2, 8) &&
          dflash_multi_verify_slots(4, 8, false) == 32 &&
          dflash_multi_verify_slots(8, 8, false) == 64 &&
          dflash_multi_verify_slots(2, 10, false) == 32,
          "dflash_multi_verify_slots preserves verify_slot_min when resident and enforces np * topk on partial banks");
    check(split_keep_batched_dflash({1, 1}) && !split_keep_batched_dflash({1, 0}) &&
          !split_keep_batched_dflash({0, 1}) && !split_keep_batched_dflash({}),
          "split_keep_batched_dflash requires every rank to agree");
    check(!qsa_use_host_gather(true, 4, true, false, false, 4) &&
          qsa_use_host_gather(true, 4, true, false, false, 1) &&
          qsa_use_host_gather(true, 4, false, false, false, 4) &&
          !qsa_use_host_gather(false, 4, true, false, false, 1),
          "qsa_use_host_gather disables shared row cache in multi-sequence d_pos steps");
    check(should_load_dflash(4, true, false, true, true, false, false, true) &&
          should_load_dflash(4, true, false, true, true, false, false, false) &&
          should_load_dflash(1, true, false, true, true, false, false, true) &&
          dflash_skip_reason(4, true, false, true, true, false, false, true) == nullptr &&
          std::string_view(dflash_skip_reason(4, true, true, false, true, false, true, false)).find("small card") != std::string_view::npos &&
          std::string_view(dflash_skip_reason(4, true, false, false, false, false, false, false)).find("fixed") != std::string_view::npos &&
          std::string_view(dflash_skip_reason(4, true, true, false, true, false, false, false)).find("VRAM") != std::string_view::npos,
          "multi-slot keeps user DFlash2 when --mmproj is active as with --np 1 and names real skip reasons");
    check(decode_arena_row_mb(size_t(24) << 30, 34) == 14 &&
          decode_arena_row_mb(size_t(16) << 30, 34) == 14 &&
          decode_arena_row_mb(size_t(48) << 30, 34) == 34 &&
          decode_arena_row_mb(0, 34) == 34,
          "decode_arena_row_mb uses 14 MB/row on <= 25 GiB cards and keeps 34 MB/row on larger cards");
    check(dfl_draft_head_free_floor(1, 1280, 768) == 768 &&
          dfl_draft_head_free_floor(4, 1052, 768) == 1820,
          "dfl_draft_head_free_floor keeps 768 MB solo and adds keep_need when slots > 1");
    {
        const auto s0 = dfl_capture_slice(0, 16384, 129115, 2176, 2176);
        const auto s1 = dfl_capture_slice(0, 1000, 3176, 2176, 2176);
        const auto s2 = dfl_capture_slice(114688, 129111, 129115, 2176, 2176);
        const auto s3 = dfl_capture_slice(129111, 129115, 129115, 2176, 2176);
        const auto s4 = dfl_capture_slice(0, 4096, 10000, 0, 2048);
        check(!s0.active && s0.skip == 0 && !s1.active && s1.skip == 0 &&
              s2.active && s2.skip == 12247 && (129111 - 114688) - s2.skip == 2176 &&
              s3.active && s3.skip == 0 && s4.active && s4.skip == 2048,
              "dfl_capture_slice skips early chunks and slices trailing ring window");
    }
    check(dfl_prefill_chunk_cap(false, true, 16384, 0, false, 32768) == 32768 &&
          dfl_prefill_chunk_cap(true, true, 16384, 4096, true, 32768) == 16384 &&
          dfl_prefill_chunk_cap(true, true, 24576, 4096, true, 32768) == 16384 &&
          dfl_prefill_chunk_cap(true, false, 32768, 4096, true, 32768) == 32768 &&
          dfl_prefill_chunk_cap(true, false, 16384, 4096, true, 32768) == 16384 &&
          dfl_prefill_chunk_cap(true, true, 16384, 8192, false, 32768) == 8192,
          "dfl_prefill_chunk_cap preserves small-card 16384 cap under ring capture");
    check(turn_grid_step_block_max(true, 2) == 1024 &&
          turn_grid_step_block_max(true, 4) == 1024 &&
          turn_grid_step_block_max(true, 1) == 512 &&
          turn_grid_step_block_max(false, 2) == 512,
          "turn_grid_step_block_max preserves block 2048 from 1024 on multi-slot small cards");
    // CPU misses: miss-driven on discrete cards (any non-resident expert), the static eighth on small cards (F26)
    {
        int owned = 0; for (int e = 0; e < 512; ++e) owned += cpu_owned(3, e);
        check(owned > 0 && owned < 512, "static partition: a fixed share of each layer");
        int e_res = 0; while (e_res < 512 && !cpu_owned(3, e_res)) ++e_res;  // an owned expert
        check(runs_on_cpu(3, e_res, true, true) && !runs_on_cpu(3, e_res, true, true, true), "an owned, resident expert: CPU when static, GPU when miss-driven");
        int e_not = 0; while (e_not < 512 && cpu_owned(3, e_not)) ++e_not;      // a not-owned expert
        check(!runs_on_cpu(3, e_not, false, true) && runs_on_cpu(3, e_not, false, true, true), "a not-owned miss: PCIe when static, CPU when miss-driven");
        check(!runs_on_cpu(3, e_not, false, false, true), "no pool for this call: never the CPU");
    }
    // adaptive CPU miss budget: the pool takes only what it finishes inside the GPU's work for the call
    check(next_cpu_budget(4, false, 0) == 3, "the GPU was idle when the pool finished: one expert fewer");
    check(next_cpu_budget(3, true, 0) == 4 && next_cpu_budget(4, true, 0) == 4, "the GPU still busy: one more, capped");
    check(next_cpu_budget(1, false, 0) == 0, "still late at one: every miss over PCIe");
    check(next_cpu_budget(0, false, 10) == 0 && next_cpu_budget(0, false, 64) == 1, "at zero: a probe call every 64 tries one again");
    // np 8 (11-05): ~16 misses per layer call; while the GPU stays busy the share climbs to the batch cap (4 per sequence)
    { int b = 4; for (int k = 0; k < 40; ++k) b = next_cpu_budget(b, true, 0, 4 * 8); check(b == 32, "np 8: the share reaches the batch cap while the GPU stays busy"); }
    { int b = 32; for (int k = 0; k < 40; ++k) b = next_cpu_budget(b, k % 2 == 0, 0, 32); check(b >= 31 && b <= 32, "alternating busy / idle holds the share"); }
    // slot tiers: the floor scales with the slot total, never exceeds the target, never drops below 64 (F39: a 6-row verify
    // routes to at most 60 distinct experts, so the split path holds at every bank size)
    check(slot_floor(157, 144, 157) == 144 && slot_floor(247, 144, 157) == 226, "floor scales each layer's target like the total");
    check(slot_floor(70, 40, 157) == 64 && slot_floor(50, 40, 157) == 50, "floor never below 64, never above the target");
    check(verify_slot_min(5, 10) == 64 && verify_slot_min(3, 10) == 40, "verify floor: 6 rows x top-10 -> 64, 4 rows -> 40");
    check(slot_floor(57, 0, 57, verify_slot_min(3, 10)) == 40, "small card: a 57-slot layer can share down to 40");
    check(slot_tiers(false), "slot tiers for any number of sequences, small cards included (12 GB refill left 4 of 48 layers without a bank)");
    check(!slot_tiers(true), "a keep override: no tiers");
    check(bank_floor_slots(1, 3, 10, 106, 256) == 40 && bank_floor_slots(1, 5, 10, 106, 256) == 64, "one sequence: the verify floor");
    check(bank_floor_slots(2, 3, 10, 106, 256) == 80, "two sequences: 2 x 4 rows x 10 experts");
    check(bank_floor_slots(4, 3, 10, 106, 256) == 90, "four sequences, 106 slots in the smallest bank: 3 active x 3 rows need the most");
    check(bank_floor_slots(2, 3, 8, 160, 256, 16) == 96 && bank_floor_slots(1, 0, 8, 160, 256, 16) == 64, "DFlash2: 6 rows for each of two, 8 rows alone");
    check(bank_floor_slots(8, 3, 8, 256, 256) == 224, "banks with every expert may shrink: 7 active x 4 rows");
    check(solo_drafts_held(7, 2, 8, 48, 256) == 2 && solo_drafts_held(7, 2, 8, 64, 256) == 7 && solo_drafts_held(7, 3, 8, 16, 256) == 1 &&
          solo_drafts_held(7, 3, 8, 256, 256) == 7 && solo_drafts_held(15, 0, 8, 100, 256) == 11, "a step alone: the rows the smallest bank holds");
    // F39: drafts are chosen from the smallest bank before a step; a bank another request's prompt then shrinks to its
    // floor still holds every expert of that step, all different, so the step never takes the waves path
    for (int seqs = 1; seqs <= 16; ++seqs) for (int d = 0; d <= 7; ++d) for (int k : {4, 8, 10}) for (int planned = 24; planned < 256; planned += 7) {
        const int least = std::min(planned, bank_floor_slots(seqs, d, k, planned, 256));
        for (int now = least; now <= planned; ++now) for (int active = 1; active <= seqs; ++active) {
            const int chosen = batch_drafts(active, d, k, now, 256);
            if (chosen < 0 || (active == 1 && planned < (d + 1) * k)) continue;  // steps alone / never fitted
            std::vector<int> all; for (int i = 0; i < active * (chosen + 1) * k; ++i) all.push_back(i);
            check(!layer_takes_waves(all, active * (chosen + 1), k, least, true), "a step keeps the split path in a bank shrunk to its floor");
            check(chosen == batch_drafts(active, d, k, planned, 256), "a bank shrunk to its floor lowers no drafts");
        }
    }
    std::vector<int> verify6; for (int i = 0; i < 60; ++i) verify6.push_back(i);
    check(!layer_takes_waves(verify6, 6, topk, slot_floor(101, 144, 157), true), "6-row verify keeps the split path at the floor");

    // regrow keep: the request's own state on top of the base, capped at the full context
    const size_t base = size_t(768) << 20, full = size_t(4000) << 20;
    check(regrow_keep_bytes(base, full, 65536, 32768) == base + full / 2, "regrow keeps a 32K request's state (half of 64K)");
    check(regrow_keep_bytes(base, full, 65536, 1 << 20) == base + full, "regrow keep never exceeds the full context's state");
    check(regrow_keep_bytes(base, full, 0, 32768) == base, "no state size known: the base only");

    // adaptive drafts
    check(keep_drafting(0.f, 0.01f), "tau 0: fixed draft count");
    check(keep_drafting(0.9f, 0.95f) && !keep_drafting(0.9f, 0.5f), "tau 0.9: stop below, continue at or above");
    check(keep_drafting(0.9f, 0.9f), "tau 0.9: equal continues");
    check(dflash_tau(true) == 0.35f && dflash_tau(false) == 0.f, "DFlash2 chain cut: 0.35 with every expert resident, full chain on discrete cards");

    // one sequence's draft count: a verify block (drafts + 1 rows) must fit the CPU expert pool when there is one
    for (int m : {1, 3, 5}) {
        const DraftPlan small = one_sequence_drafts(m, kCpuPoolRows);
        check(small.drafts + 1 <= kCpuPoolRows && !small.adaptive, "CPU pool: the verify block fits the pool's rows, fixed length");
        check(small.drafts >= 1 && small.drafts <= m, "CPU pool: at least one draft, never more than the manifest's");
    }
    check(cpu_pool_rows(0, true) == 0 && cpu_pool_rows(15, true) == kCpuPoolRows && cpu_pool_rows(15, false) == kCpuPoolMaxRows,
          "pool rows: no pool, none; a small card's 4-row block; a discrete card's 64");
    check(one_sequence_drafts(3, 0).drafts == 5 && one_sequence_drafts(3, 0).adaptive, "no CPU pool: adaptive, up to 5");
    check(one_sequence_drafts(7, 0).drafts == 7, "no CPU pool: a larger manifest count stays");
    check(one_sequence_drafts(3, 0, true).drafts == 7 && one_sequence_drafts(3, 0, true).adaptive, "every expert resident: adaptive, up to 7");
    check(one_sequence_drafts(3, kCpuPoolRows, true).drafts + 1 <= kCpuPoolRows, "CPU pool wins over residency");
    check(one_sequence_drafts(3, kCpuPoolMaxRows).drafts == 5 && one_sequence_drafts(3, kCpuPoolMaxRows).adaptive,
          "discrete card's pool (64 rows): adaptive, up to 5 (was capped at 3 fixed)");
    check(sequence_drafts(3, false, 15, 32, false, false).adaptive && !sequence_drafts(3, false, 15, 32, false, true).adaptive,
          "--exact off: a discrete card keeps the adaptive block, a small card the pool's 4 rows");
    check(draft_head_as_q4_0(14) && draft_head_as_q4_0(8) && draft_head_as_q4_0(1) && !draft_head_as_q4_0(2) && !draft_head_as_q4_0(12) &&
          !draft_head_as_q4_0(23), "draft head: wider heads become Q4_0, 4-bit and smaller ones stay");
    check(auto_slot_drafts(3, 5, 512, 512, 0) == 7, "slots=auto with every expert resident drafts up to 7 (GB10 drafted 5)");
    check(auto_slot_drafts(3, 5, 159, 512, 0) == 5, "slots=auto on a 24 GB card keeps 5");
    check(auto_slot_drafts(3, 3, 512, 512, kCpuPoolRows) == 3, "CPU pool keeps its block");
    check(auto_slot_drafts(0, 0, 512, 512, 0) == 0, "no MTP: no drafts");
    check(one_sequence_drafts(0, 0).drafts == 0 && !one_sequence_drafts(0, kCpuPoolRows).adaptive, "no MTP: no drafts");
    // a small card that must run exact: the CPU pool never runs, so the pool's row limit must not hold the block to 3
    // drafts (16 GB 3090 IQ3_S, 11-11: decode 78.6 -> 89.3 tok/s at 1.2K, the same 192 greedy tokens)
    check(sequence_drafts(3, true, -1, 32).drafts == 5 && sequence_drafts(3, true, -1, 32).adaptive,
          "--exact on: no CPU pool, so the adaptive 5-draft block (not the pool's 3)");
    if (kCpuMissPoolBuilt) check(sequence_drafts(3, false, -1, 32).drafts + 1 <= kCpuPoolRows && !sequence_drafts(3, false, -1, 32).adaptive,
                                 "--exact off: the pool runs, the block stays inside its rows");
    else check(sequence_drafts(5, false, -1, 32).drafts == 5 && sequence_drafts(5, false, -1, 32).adaptive,
               "arm64 --exact off: no CPU pool, so the adaptive block as with --exact on");
    check(sequence_drafts(5, false, 0, 32).drafts == 5 && sequence_drafts(5, false, 0, 32).adaptive,
          "TQFN_CPU_MISS=0 with --exact off: no pool either, adaptive drafts");
    if (kCpuMissPoolBuilt) check(sequence_drafts(3, false, -1, 4).drafts == 3, "--exact off on 4 cores: one pool thread, the 4-row block");
    // prefill chunk of a small card: the prompt's own length, 1 KiB up, never above the cap
    check(small_card_chunk(1218, 32768) == 2048, "1.2K prompt: a 2K chunk, not the engine's 16K");
    check(small_card_chunk(8520, 32768) == 9216, "8.5K prompt: its own length, one chunk");
    check(small_card_chunk(25319, 32768) == 25600, "25.3K prompt: 25.6K, the largest the plan can take");
    check(small_card_chunk(25319, 16384) == 16384 && small_card_chunk(40000, 32768) == 32768, "capped at the max chunk");
    check(small_card_chunk(1, 32768) == 1024 && small_card_chunk(0, 32768) == 0, "tiny and empty prompts");
    // #232: --prefill-chunk caps a small card's prompt chunk, it does not size a short prompt
    check(small_card_prompt_chunk(257, true, true, 12288, 32768) == 1024, "#232: 257 tokens with --prefill-chunk 12288: one 1K chunk");
    check(small_card_prompt_chunk(14673, true, true, 12288, 32768) == 12288, "#232: 14.7K tokens: chunks of the set 12288");
    check(small_card_prompt_chunk(257, true, false, 16384, 32768) == 1024 && small_card_prompt_chunk(25319, true, false, 16384, 32768) == 25600,
          "unset: the prompt's own length up to the small-card max (unchanged)");
    check(small_card_prompt_chunk(257, false, true, 12288, 32768) == 12288 && small_card_prompt_chunk(257, false, false, 16384, 32768) == 16384,
          "a card that is not small takes the engine chunk (unchanged)");
    check(short_prompt_chunk(300, 16384) == 2048 && short_prompt_chunk(2049, 16384) == 3072, "short prompt: its own length, at least 2K");
    check(short_prompt_chunk(16384, 16384) == 16384 && short_prompt_chunk(16385, 16384) == 16384 && short_prompt_chunk(0, 16384) == 16384,
          "a prompt of a chunk or more keeps the engine chunk");

    // parking the LM heads for a multi-chunk prompt: only when their room can make the whole prompt one chunk (the pin +
    // unpark is ~1.1 s of TTFT, and a 25.3K prompt at 16 GB cannot reach one chunk with 11.1 GB free)
    {
        const size_t mb = size_t(1) << 20;
        check(!park_heads_for_one_chunk(12405 * mb, 11098 * mb, 634 * mb, 0), "16 GB 25.3K: one chunk needs 12.4 GB of 11.7 GB -> no park");
        check(park_heads_for_one_chunk(12405 * mb, 11900 * mb, 634 * mb, 0), "12.5 GB free + the heads: the probe can succeed, park");
        check(park_heads_for_one_chunk(12405 * mb, 11098 * mb, 634 * mb, 700 * mb), "a trim that hands back 700 MB counts too");
        check(park_heads_for_one_chunk(9240 * mb, 9000 * mb, 634 * mb, 0), "an 8.5K prompt fits one chunk with the heads' room");
        check(park_heads_for_one_chunk(12405 * mb, 11098 * mb, 0, 0) && park_heads_for_one_chunk(0, 11098 * mb, 634 * mb, 0),
              "nothing known (non-resident heads, no plan): keep the old probe");
    }

    // CPU-owned experts: the device an expert runs on does not depend on residency (F26), owned experts stay out of banks
    {
        int owned = 0, same = 1;
        for (int l = 0; l < 48; ++l) for (int e = 0; e < 512; ++e) {
            owned += cpu_owned(l, e);
            same &= runs_on_cpu(l, e, true, true) == runs_on_cpu(l, e, false, true);
            same &= !runs_on_cpu(l, e, false, false);
        }
        check(same != 0, "an expert runs on the same device whether it is resident or not; no pool: always the GPU");
        check(owned > 48 * 512 / 8 * 9 / 10 && owned < 48 * 512 / 8 * 11 / 10, "about an eighth of the experts are owned");
        std::vector<int> cnt(512, 0); for (int e = 0; e < 512; ++e) cnt[size_t(e)] = (e * 37) % 11;
        const auto top = bank_experts(cnt, 7, 57, true); bool clean = top.size() == 57;
        for (int e : top) clean &= !cpu_owned(7, e) && cnt[size_t(e)] > 0;
        for (size_t i = 1; i < top.size(); ++i) clean &= cnt[size_t(top[i - 1])] >= cnt[size_t(top[i])];
        check(clean, "a bank's experts: most routed first, no owned expert when the pool computes them");
        {   // experts read from the GGUF on demand (31 GB RAM: no pack): every routed expert goes through the bank, which holds
            // fewer than a long chunk routes (.77 rc170d: any prompt of 256+ tokens failed "active set exceeds slots")
            const std::vector<int> hot{1, 2, 3, 4, 5, 6, 7};
            const auto ps = bank_passes(hot, 3, [](int e) { return e == 5 || e == 6; });
            bool fits = !ps.empty(); std::vector<int> all;
            for (const auto & p : ps) { fits = fits && !p.empty() && p.size() <= 3; all.insert(all.end(), p.begin(), p.end()); }
            std::sort(all.begin(), all.end());
            check(fits && all == hot, "bank passes: every routed expert once, no pass larger than the bank");
            check(ps.size() == 3 && ps[0].size() == 3 && std::count(ps[0].begin(), ps[0].end(), 5) && std::count(ps[0].begin(), ps[0].end(), 6),
                  "bank passes: resident experts in the first pass (no load)");
            check(bank_passes(hot, 7, [](int) { return false; }) == std::vector<std::vector<int>>{hot}, "bank passes: one pass when the bank holds them all");
            // slots of their own size: a bank of 7 that holds only two of these at a time
            const auto two = [](const std::vector<int> &, size_t, size_t count) { return std::min<size_t>(count, 2); };
            size_t held = 0; bool small = true;
            for (const auto & p : bank_passes(hot, 7, [](int) { return false; }, two)) { held += p.size(); small = small && p.size() <= 2; }
            check(small && held == hot.size(), "bank passes: every expert once, never more than fit together");
        }
        check(bank_experts(cnt, 7, 1000, false).size() == size_t(512 - std::count(cnt.begin(), cnt.end(), 0)), "no pool: every routed expert");
        // staging slices: smaller for a prompt the engine chunk covers (the room goes to resident banks), the measured
        // 128-expert slices for a longer prompt (its plan and its text are the measured ones)
        check(small_card_stage(true, false, 128, 1220, 16384) == 64 && small_card_stage(true, false, 128, 8520, 16384) == 64,
              "small card, prompt inside the engine chunk: 64-expert slices");
        check(small_card_stage(true, false, 128, 25319, 16384) == 128 && small_card_stage(false, false, 128, 1220, 16384) == 128,
              "longer prompt or a big card: the engine's slices");
        check(small_card_stage(true, true, 96, 1220, 16384) == 96 && small_card_stage(true, false, 32, 1220, 16384) == 32,
              "--prefill-stage wins; an already smaller setting stays");
        // MTP catch-up piece: the MTP experts stream once per piece, so a 25K prompt takes 4K pieces, a short one its own size
        check(mtp_piece_tokens(25319) == 4096 && mtp_piece_tokens(9000) == 4096, "a long prompt: 4096-position MTP pieces");
        check(mtp_piece_tokens(1000) == 1000 && mtp_piece_tokens(0) == 1, "short or empty: one piece of its own size");
    }

    // packed experts without a pack file: built in memory on a discrete GPU, never on a GPU sharing system memory
    const double GB = 1e9;
    check(build_pack_in_memory(false, false, false, 51 * GB, 128 * GB), "no pack file, discrete GPU, 128 GB RAM: build the pack from the GGUF");
    check(!build_pack_in_memory(true, false, false, 51 * GB, 128 * GB), "a pack file is used as given");
    check(!build_pack_in_memory(false, true, false, 51 * GB, 128 * GB), "GB10 (integrated): no pack built");
    // a 64 GB scope (68.7 GB limit, 67.8 GB available at load): the pack + 3.8 GB prompt buffers + 1.4 GB MTP + 5 GB reserve fit
    check(build_pack_in_memory(false, false, false, 51 * GB * 1.02, 68.7 * GB, 67.8 * GB, 10.2 * GB), "64 GB scope: the pack fits beside a full prompt");
    check(!build_pack_in_memory(false, false, false, 51 * GB * 1.02, 31 * GB, 29 * GB, 10.2 * GB), "31 GB: no pack (host tier)");
    check(!build_pack_in_memory(false, false, false, 51 * GB * 1.02, 64 * GB, 58 * GB, 10.2 * GB), "a box with 58 GB available: no pack");
    // 31 GiB discrete desktop with ~5 GiB background daemons (27.9 GB available): <= 0.6 * RAM alone must not bypass beside_bytes
    check(!build_pack_in_memory(false, false, false, 16.6 * GB * 1.02, 33.3 * GB, 27.9 * GB, 12.5 * GB),
          "31 GiB host at 262K: pack + beside exceeds available RAM despite <= 0.6 * physical RAM");
    check(build_pack_in_memory(false, false, false, 16.6 * GB * 1.02, 33.3 * GB, 27.9 * GB, 8.6 * GB),
          "31 GiB host at 131K: pack + beside fits within available RAM");
    check(qsa_host_raw_fits(64ULL << 20, 4ULL << 30) && !qsa_host_raw_fits(1280ULL << 20, 3ULL << 30) &&
          qsa_host_raw_fits(64ULL << 20, 0),
          "qsa_host_raw_fits requires min 2 GiB headroom when MemAvailable is known");
    check(warm_prefill_chunk({1}) && warm_prefill_chunk({1, 1, 1}), "warm-up chunk where every rank reads packed experts");
    {   // split RAM cap: .77 (31 GB, ~28 GB available), 20 GB reserve; at 128K the head (last rank) holds 5.0 GB of residual rows
        // and 2.0 GB of embeddings; the K/V tail adds 0.05 byte per pack byte
        const uint64_t GiB = uint64_t(1) << 30;
        const uint64_t head = 7 * GiB, ram = 31 * GiB, avail = 28 * GiB;
        const uint64_t c_head = split_ram_cap(avail, ram, kSplitHostReserve, head, 0.05), c_mid = split_ram_cap(avail, ram, kSplitHostReserve, 0, 0.05);
        check(c_head < GiB && c_head + head + kSplitHostReserve <= avail, "31 GB head rank at 128K: under 1 GB of pack, 20 GB stay");
        check(c_mid > 7 * GiB && c_mid < 8 * GiB, "31 GB middle rank: about 7.6 GB of pack");
        check(split_ram_cap(110 * GiB, 125 * GiB, kSplitHostReserve, head, 0.05) == uint64_t(0.6 * double(125 * GiB) / 1.02), "125 GB box: the pinned pack rule binds");
        check(split_ram_cap(15 * GiB, ram, kSplitHostReserve, 0, 0) == 0, "less available than the reserve: no pack");
        // with the fixed per-rank cost (4 GB + the 1.5 GB MTP pack) the 128K head rank on a 31 GB box has no room at all
        check(split_ram_cap(31 * GiB, ram, kSplitHostReserve, head, 0.05, kSplitHostFixed + 3 * GiB / 2) == 0,
              "31 GB head rank at 128K with the fixed cost: no room (refused at start)");
    }
    check(!warm_prefill_chunk({1, 0}) && !warm_prefill_chunk({0}), "--split layer: one rank without a pack skips it on every rank");
    // 2x RTX 4090, 124 GB (11-18): each --split layer rank packed all 48 layers (2 x 51 GB); a rank holds its own half
    {
        const std::vector<uint64_t> base = {0, 100, 200, 300}, block = {10, 10, 10, 10};
        const auto all = tqllm::packed_span(base, block, 10, 0, 4), r1 = tqllm::packed_span(base, block, 10, 2, 4), r0 = tqllm::packed_span(base, block, 10, 0, 2);
        check(all.first == 0 && all.second == 400, "packed_span: every layer");
        check(r0.first == 0 && r0.second == 200 && r1.first == 200 && r1.second == 400, "packed_span: each rank its own half, no overlap");
        check(build_pack_in_memory(false, false, false, 25.5 * GB, 124 * GB / 2), "2 ranks on 124 GB: each packs its 25.5 GB half");
        check(!build_pack_in_memory(false, false, false, 51 * GB, 124 * GB / 2), "a whole 51 GB pack per rank would not fit its share");
    }
    check(!build_pack_in_memory(false, false, true, 51 * GB, 128 * GB), "hot/cold manages expert memory: no pack built");
    check(!build_pack_in_memory(false, false, false, 51 * GB, 64 * GB) && !build_pack_in_memory(false, false, false, 51 * GB, 24 * GB),
          "a 51 GB pack is not pinned on a 64 GB or 24 GB machine");
    {   // host tier under the banks (experts read from the GGUF on demand), .77: 29 GB available, 2 MB blocks
        const uint64_t G = uint64_t(1) << 30, blk = 2070000;
        const int n = host_tier_blocks(29 * G, 7 * G, G, kHostTierReserve, blk, 16080, 512);
        check(n == int((29 * G - 7 * G - G - kHostTierReserve) / blk), "31 GB box: the tier takes what the prompt buffers, ring and reserve leave");
        check(host_tier_blocks(200 * G, 7 * G, G, kHostTierReserve, blk, 16080, 512) == 16080, "never more blocks than the experts off the card");
        check(host_tier_blocks(13 * G, 7 * G, G, kHostTierReserve, blk, 16080, 512) == 0, "no tier when the RAM is taken (below min blocks)");
        check(host_tier_blocks(10 * G, 0, 0, kHostTierReserve, 0, 16080, 512) == 0, "no block size: no tier");
    }
    check(read_rows_randomly("per_layer_token_embd.weight", 28.8 * GB, 31 * GB) && !read_rows_randomly("per_layer_token_embd.weight", 28.8 * GB, 125 * GB)
          && !read_rows_randomly("token_embd.weight", 2 * GB, 31 * GB), "31 GB box: the 28.8 GB per-layer embedding is read row by row, no read-ahead; 125 GB warms it");
    {   // layer-outer prefill: the chunks before the snapshot boundary, each 256+ tokens, at least two
        using S = std::vector<std::pair<int, int>>;
        check(layer_outer_chunks(S{{0, 16384}, {16384, 31985}, {31985, 32049}}, 31985) == 2, "32K: both 16K chunks, not the 64-token tail");
        check(layer_outer_chunks(S{{31985, 48369}, {48369, 64753}, {64753, 81137}, {81137, 97521}, {97521, 113905}, {113905, 122678}, {122678, 122742}}, 122678) == 6,
              "128K after a 32K turn: six chunks, the tail after the snapshot runs as before");
        check(layer_outer_chunks(S{{0, 16384}, {16384, 20000}}, 0) == 2, "no snapshot: every chunk");
        check(layer_outer_chunks(S{{0, 16384}, {16384, 16500}, {16500, 20000}}, 0) == 0, "a short chunk second: one layer-major chunk only, nothing to gain");
        check(layer_outer_chunks(S{{0, 9000}}, 0) == 0, "one chunk: as before");
        // #592: stream passes never underflow when outer > plan.chunks, max span scans all spans, group tokens checks every group
        S s65; for (int i = 0; i < 64; ++i) s65.push_back({i * 1370, (i + 1) * 1370}); s65.push_back({64 * 1370, 64 * 1370 + 20});
        check(layer_outer_chunks(s65, 64 * 1370) == 64 && layer_outer_stream_passes(s65, 64, 64) == 1 && layer_outer_stream_passes(s65, 64, 20) == 4,
              "#592: 65-msg turn prompt counts 1 pass for g=64 and 4 passes for g=20 (ignoring 20-token tail)");
        S s65_long_tail = s65; s65_long_tail.back() = {64 * 1370, 64 * 1370 + 4000};
        check(layer_outer_stream_passes(s65_long_tail, 64, 64) == 2 && layer_outer_max_span(s65_long_tail) == 4000,
              "#592: trailing >=256 span adds 1 stream pass and updates max_span across all spans");
        check(layer_outer_stream_passes(s65, 0, 1) == 64 && layer_outer_max_span(s65) == 1370,
              "#592: outer=0 counts all >=256 spans; max_span matches longest span");
        const S uneven{{0, 500}, {500, 1000}, {1000, 9000}, {9000, 17000}};
        check(layer_outer_group_tokens(uneven, 4, 2) == 16000 && layer_outer_group_tokens(uneven, 4, 4) == 17000 && layer_outer_group_tokens(uneven, 4, 1) == 8000,
              "#592: layer_outer_group_tokens returns the worst consecutive group (not just group 0)");
        check(turn_unread_splits({1024, 2400, 3800, 5200}, 2400) == 2 && turn_unread_splits({1024, 2400}, 0) == 2,
              "#592: turn_unread_splits counts splits strictly past P0");
    }

    {   // the HF manifest's 3090 plan on a GB10 (512 slots = every expert): no layer below 512
        const std::vector<int> plan{314, 291, 269, 160, 189, 219, 248, 239, 208, 135, 212, 160, 128, 145};
        const auto all = scale_layer_slots(plan, 512, 512);
        check(*std::min_element(all.begin(), all.end()) == 512, "every expert fits: each layer keeps all experts");
        const auto some = scale_layer_slots(plan, 200, 512); long sum = 0; for (int c : some) sum += c;
        check(std::abs(sum - 200L * long(plan.size())) <= long(plan.size()) && some[0] > some[9], "smaller card: plan scaled to the budget, shape kept");
    }
    {   // 2x RTX 4090 --split layer (11-14): the 48-layer profile scaled over all layers left rank 1 (layers 24-47, the colder
        // half) 1,146 slot-layers short of 381 x 24 (2.3 GB idle) and pushed rank 0 over its budget; 5 layers clamped at 512
        const std::vector<int> prof{314,291,269,160,189,219,248,239,208,135,212,160,227,227,172,128,128,145,227,169,164,197,236,141,
                                    152,134,182,137,189,167,167,128,128,135,213,143,153,170,226,128,129,140,161,131,140,140,176,165};
        auto sum = [](const std::vector<int> & v, size_t a, size_t b) { long t = 0; for (size_t i = a; i < b; ++i) t += v[i]; return t; };
        const auto all = scale_layer_slots(prof, 381, 512);
        check(std::abs(sum(all, 0, 48) - 381L * 48) <= 48, "water-filling: clamped layers' slots go to the others (total kept)");
        check(*std::max_element(all.begin(), all.end()) <= 512 && all[0] == 512, "a hot layer keeps every expert, never more");
        for (int r = 0; r < 2; ++r) {
            std::vector<bool> owned(48, false); for (size_t l = size_t(r) * 24; l < size_t(r + 1) * 24; ++l) owned[l] = true;
            const auto mine = scale_owned_layer_slots(prof, owned, 381, 512);
            const long got = sum(mine, size_t(r) * 24, size_t(r + 1) * 24);
            check(std::abs(got - 381L * 24) <= 24, r ? "split rank 1: its own 24 layers get 381 x 24 slots (was 7,998)" : "split rank 0: 381 x 24, not over budget (was 9,935)");
        }
        std::vector<bool> every(48, true);
        check(scale_owned_layer_slots(prof, every, 200, 512) == scale_layer_slots(prof, 200, 512), "one card: same as before");
    }
    check(bank_budget_bytes(true, 18.0, size_t(120) << 30) == size_t(120) << 30, "slots=auto: banks capped by the device, not budget_gb");
    check(bank_budget_bytes(false, 18.0, size_t(120) << 30) == size_t(18) << 30, "fixed slots: budget_gb as given");
    check(prefill_chunk(16384, 8) == 16384 && prefill_chunk(16384, 8192) == 16384, "prefill chunk: the engine setting, manifest key or not");
    check(prefill_chunk(0, 8192) == 8192, "prefill chunk: the manifest value only when the setting is off");
    check(drop_layer_after_pack("blk.7.ffn_gate_exps.weight", 7), "copied layer expert pages may be dropped");
    check(drop_layer_after_pack("blk.7.ffn_gate_exps.weight.1", 7) &&
          drop_layer_after_pack("blk.7.ffn_down_exps.weight.2", 7), "rate-group expert part pages may be dropped");
    check(!drop_layer_after_pack("blk.7.ffn_gate_exps.weight.group", 7) &&
          !drop_layer_after_pack("blk.7.ffn_gate_exps.weight.3", 7), "rate-group index tensor stays cached");
    check(!drop_layer_after_pack("blk.70.ffn_gate_exps.weight", 7) &&
          !drop_layer_after_pack("blk.8.ffn_gate_exps.weight", 7), "other layers remain cached");
    check(!drop_layer_after_pack("blk.7.attn_qkv.weight", 7) &&
          !drop_layer_after_pack("per_layer_token_embd.weight", 7), "dense and embedding pages remain cached");
    check(drop_after_pack("blk.7.ffn_gate_exps.weight") && drop_after_pack("blk.47.ffn_down_exps.weight") &&
          drop_after_pack("blk.7.ffn_gate_exps.weight.1") && drop_after_pack("blk.47.ffn_down_exps.weight.2"), "trunk expert pages may be dropped after the pack");
    check(!drop_after_pack("blk.7.ffn_gate_exps.weight.group") &&
          !drop_after_pack("per_layer_token_embd.weight") && !drop_after_pack("token_embd.weight") && !drop_after_pack("blk.0.attn_qkv.weight"),
          "the per-layer token embedding and dense tensors stay cached");
    check(warm_at_start("per_layer_token_embd.weight", 28.8e9, 128e9) && !warm_at_start("blk.0.ffn_gate_exps.weight", 1e9, 128e9),
          "the per-layer token embedding is read at start-up");
    check(!warm_at_start("per_layer_token_embd.weight", 28.8e9, 24.7e9), "no start-up read of a 28.8 GB embedding on a 23 GiB host");
    // a 64 GB scope after a 51 GB pinned pack: ~14 GB left, the 28.8 GB table cannot stay cached: rows read on demand
    check(!warm_at_start("per_layer_token_embd.weight", 28.8e9, 68.7e9, 14e9) && read_rows_randomly("per_layer_token_embd.weight", 28.8e9, 68.7e9, 14e9),
          "64 GB scope beside the pinned pack: no start-up read, rows read on demand");
    check(warm_at_start("per_layer_token_embd.weight", 28.8e9, 134e9, 70e9), "125 GB box after the pack: warmed as before");
    // per-layer decode graphs: on unified memory (GB10 +5-6 %) and on PCIe cards before Blackwell (3090: off cost chat
    // 86.5 -> 83.9 tok/s, 32K 75.8 -> 73.9); off on Blackwell PCIe cards (5090: chat 128 -> 154 with graphs off)
    {   // --prompt-cache: an agent's next turn = the last prompt (its tail re-rendered) + a new message
        const std::vector<int> seq{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        const int snap = snapshot_at(10, 0, 2);
        check(snap == 8 && snapshot_at(10, 7, 2) == 0 && snapshot_at(3, 0, 2) == 0, "snapshot kTail before the end, only when the new part is >= 2 x kTail");
        check(reusable_prefix(seq, snap, std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 99, 11}) == 8, "next turn: equal through the token at snap -> reuse [0, snap)");
        check(reusable_prefix(seq, snap, std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7, 8, 42, 10}) == 0, "the token at snap differs (MTP pair snap - 1): no reuse");
        check(reusable_prefix(seq, snap, std::vector<uint32_t>{1, 2, 3, 0, 5, 6, 7, 8, 9}) == 0, "an earlier token differs: no reuse");
        check(reusable_prefix(seq, snap, std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7, 8}) == 0, "a prompt no longer than snap: no reuse");
        check(reusable_prefix(seq, 0, std::vector<uint32_t>{1, 2, 3}) == 0, "no snapshot: no reuse");
        {   // a long chat: a difference in the first or the last compared token counts, one after it does not
            std::vector<int> kept(131072); for (size_t i = 0; i < kept.size(); ++i) kept[i] = int(i * 7 % 248000);
            const int at = 131000; std::vector<uint32_t> next(kept.begin(), kept.end());
            check(reusable_prefix(kept, at, next) == at, "131K tokens equal: reused");
            auto other = next; other[0] ^= 1u; check(reusable_prefix(kept, at, other) == 0, "the first token differs: no reuse");
            other = next; other[size_t(at)] ^= 1u << 17; check(reusable_prefix(kept, at, other) == 0, "the token at snap differs: no reuse");
            other = next; other[size_t(at) + 1] ^= 1u; check(reusable_prefix(kept, at, other) == at, "a token after snap differs: reused");
        }
        {   // the reply's state: prompt {1..8}, output {9, 10} (10 not fed) -> live 9; the next turn repeats prompt ++ output
            check(reusable_from(seq, 9, 6, std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}) == 9, "next turn = prompt ++ reply ++ message: reuse [0, live)");
            check(reusable_from(seq, 9, 6, std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 99, 11}) == 6, "the last output token differs: the snapshot");
            check(reusable_from(seq, 9, 6, std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7, 8}) == 6, "the same prompt again: the snapshot");
            check(reusable_from(seq, 9, 6, std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}) == 9, "prompt ++ reply and nothing more: reads only the last output token");
            check(reusable_from(seq, 9, 6, std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9}) == 6, "a prompt no longer than live: the snapshot");
            check(reusable_from(seq, 0, 6, std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}) == 6, "no live state (several slots, aborted): the snapshot");
            // a step that accepted 4 rows with room for 2 more output tokens keeps 2 (the state ends with the output)
            check(reused_read_rows(true, 0, 29, 16384) == 8 && reused_read_rows(true, 0, 300, 16384) == 16384,
                  "a short new part after the reply's state reads in decode-size steps; a long one in chunks");
            check(reused_read_rows(false, 0, 64, 16384) == 16384 && reused_read_rows(false, 8, 29, 16384) == 8,
                  "a restored tail reads with the step size of the read that took its snapshot");
            check((refill_rebuilds({3, 7, 9}, [](int l) { return l != 7; }) == std::vector<int>{3, 9}), "lent layers with a bank built mid-prompt are rebuilt by the refill");
            {   // the rows a decode step keeps, for `accepted` rows the model agrees with and room for `room` more tokens
                auto rows_kept = [](int accepted, int room, std::vector<int> & out) {
                    tqllm::spec::SpecBlock<int> b;
                    b.tok = {10, 11, 12, 13};
                    std::vector<int> v = {11, 12, 13, 14};
                    if (accepted < 4) v[size_t(accepted) - 1] = 99;
                    out = {10};
                    return keep_rows(out, 1 + room, b, v, [](int t) { return t == 7; }).rows();
                };
                std::vector<int> a, b, c, d;
                check(rows_kept(4, 2, a) == 2 && rows_kept(3, 9, b) == 3 && rows_kept(1, 1, c) == 1, "rows kept at the max_tokens cut");
                check(a == std::vector<int>({10, 11, 12}) && b == std::vector<int>({10, 11, 12, 99}) && c == std::vector<int>({10, 99}),
                      "the reply ends where the kept rows end");
                check(rows_kept(4, 0, d) == 1 && d.size() == 1, "a cancelled reply takes no more tokens; its last step keeps the anchor's row");
            }
        }
        // one slot keeps its conversation too (a chat's next turn read the whole conversation again before)
        check(prompt_cache_keeps(true, 1) && prompt_cache_keeps(true, 8) && !prompt_cache_keeps(false, 1) && !prompt_cache_keeps(false, 8),
              "--prompt-cache on keeps the sequence with one slot as with several");
        {   // the prompt park's byte budget (park_budget_bytes) and default size (park_spaces)
            constexpr size_t GB = size_t(1) << 30;
            check(park_budget_bytes(false, 0, 2 * GB, 62 * GB) == 0, "RTX 3090: no host room above the reserve parks nothing");
            check(park_budget_bytes(false, 0, 23 * GB, 62 * GB) == (13 * GB) / 2,
                  "RTX 3090, 62 GB RAM, 23 GB available: half of what is above the 10 GB reserve (the device's ~2 GB free no longer decides)");
            check(park_budget_bytes(false, 6 * GB, 17 * GB, 62 * GB) == 6 * GB + (7 * GB) / 2, "what the park holds stays in its budget");
            check(park_budget_bytes(false, 14 * GB, 40 * GB, 62 * GB) == 62 * GB / 4, "at most a quarter of RAM");
            check(park_budget_bytes(false, 0, 200 * GB, 256 * GB) == 16 * GB, "at most 16 GB");
            check(park_budget_bytes(false, 0, 40 * GB, 256 * GB) == (8 * GB) / 2, "reserve: an eighth of a large RAM");
            // RTX 5060 Ti PC, 31 GB RAM, 9.8 GB available beside the model: a fixed 10 GB reserve parked nothing, and going back
            // to a 50K chat (1.9 GB) read it again (20 s; 1.3 s when parked)
            check(park_budget_bytes(false, 0, 98 * GB / 10, 31 * GB) >= 2 * GB, "31 GB RAM: a 50K chat has room in the park");
            check(park_budget_bytes(false, 0, 5 * GB, 31 * GB) == 0, "31 GB RAM: a sixth of it stays free");
            check(park_budget_bytes(false, 0, 6 * GB, 16 * GB) > 0 && park_budget_bytes(false, 0, 5 * GB / 2, 16 * GB) == 0, "16 GB RAM: the same rule");
            for (size_t r = 60; r <= 256; r += 4)  // from 60 GB RAM the reserve is what it was: 10 GB or an eighth of RAM
                check(park_reserve_bytes(false, r * GB) == std::max(10 * GB, r * GB / 8), "large RAM: reserve unchanged");
            {   // 31.26 GB PC with ~9 GB free: 8K (345 MB) is parked, active 50K slot holds 1.18 GB host K/V + QSA mirror
                // while free is 7.72 GB, and 50K export is 1.75 GB; without reclaim_bytes the budget falls short (1.59 GB)
                // and refuses 50K, while with reclaim_bytes the released slot host state restores the park budget above 8K+50K
                constexpr size_t MB = size_t(1) << 20;
                const size_t ram31 = 32010 * MB;
                check(park_budget_bytes(false, 345 * MB, 7908 * MB, ram31) < 345 * MB + 1793 * MB,
                      "31 GB RAM without reclaim: outgoing slot host state makes budget appear too small");
                check(park_budget_bytes(false, 345 * MB, 7908 * MB, ram31, 1208 * MB) >= 345 * MB + 1793 * MB,
                      "31 GB RAM with reclaim: 50K fits alongside 8K while keeping > 6 GB reserve");
                check(park_budget_bytes(false, 0, 7950 * MB, ram31, 1208 * MB) >= 1793 * MB,
                      "31 GB RAM one slot with reclaim: 50K fits on first park");
                check(park_budget_bytes(false, 345 * MB, 4 * GB, ram31, 1 * GB) == 345 * MB,
                      "31 GB RAM: even with reclaim, free below reserve refuses additional state");
            }
            check(park_budget_bytes(true, 0, 30 * GB, 128 * GB) == 4 * GB && park_budget_bytes(true, 0, 24 * GB, 128 * GB) == 2 * GB &&
                  park_budget_bytes(true, 1 * GB, 10 * GB, 128 * GB) == 1 * GB, "unified memory: 20 GB reserve, 4 GB cap, as before");
            check(park_spaces(-1, 1) == 8 && park_spaces(-1, 4) == 16 && park_spaces(3, 1) == 3, "park spaces: 4 per slot, at least 8; N when given");
        }
        // its kept K/V: this request + the reply + a next message, never the whole slot context
        check(cached_sequence_rows(32000, 512, 131072) == 32000 + 512 + 16 + 4096, "kept sequence: the request plus 4096 rows for the next turn");
        check(cached_sequence_rows(32000, 8192, 131072) == 32000 + 8192 + 16 + 8192 + 2048, "kept sequence: room for a max_tokens reply and a message");
        check(cached_sequence_rows(128000, 4096, 131072) == 131072, "kept sequence: never past the slot context");
        check(kept_sequence_fits(33000, 512, 36624) && !kept_sequence_fits(36200, 512, 36624), "a turn that outgrew the kept K/V does not fit it");
        {   // a follow-up turn of a 198K conversation: need 5377 MB with a 1876 MB peak, 2700 MB of K/V resident
            using tqllm::flashnext::resident_kv_in_plan;
            const size_t MB = size_t(1) << 20;
            check(resident_kv_in_plan(2700 * MB, 5377 * MB, 1876 * MB) == 2700 * MB, "resident K/V comes off the ledger's need");
            using tqllm::flashnext::plan_attention_layers;
            check(plan_attention_layers(10, 5, true, true) == 6 && plan_attention_layers(10, 5, true, false) == 5,
                  "--split layer: a rank plans its own attention layers' K/V (and the MTP layer's where it drafts)");
            check(plan_attention_layers(10, 10, false, true) == 10, "one device plans every attention layer, as before");
            check(resident_kv_in_plan(4000 * MB, 5377 * MB, 1876 * MB) == 3501 * MB, "never more than the plan's context term");
            check(resident_kv_in_plan(0, 5377 * MB, 1876 * MB) == 0 && resident_kv_in_plan(100 * MB, 1000 * MB, 2000 * MB) == 0,
                  "a cold prompt, or a need below its peak, keeps the whole need");
        }
        check(kept_sequence_rows(33000, 512, 36864, 131072) == 36864, "a turn that fits keeps the kept K/V as it is");
        // GB10 rc170d gate, 128K chat: turn 1 (119511 + 24) kept 123904 rows, turn 5 (122480 + 1500) needs 123996: it keeps
        // its prefix and the K/V grows (it read the whole prompt again: 64 s to the first token instead of 0.3 s)
        check(kept_sequence_rows(122480, 1500, 123904, 131072) == 131072, "a turn that outgrew the kept K/V grows it, up to the slot context");
        check(kept_sequence_rows(40000, 512, 36864, 131072) == 36864 + 36864 / 4, "the kept K/V grows by a quarter at least (a long chat does not regrow every turn)");
        check(kept_sequence_rows(60000, 512, 36864, 131072) == cached_sequence_rows(60000, 512, 131072), "a large step grows to the request plus room for the next turn");
        // quantized K/V: a kept prefix below the indexer budget is reused only with its BF16 attention rows
        check(kept_prefix_lacks_dense(1862, 4160, true, false), "a parked qsa-q8 conversation kept at 1862 tokens is read again");
        check(!kept_prefix_lacks_dense(1862, 4160, true, true) && !kept_prefix_lacks_dense(1862, 4160, false, false),
              "with its BF16 rows, or BF16 K/V, the prefix is reused");
        check(!kept_prefix_lacks_dense(4160, 4160, true, false) && !kept_prefix_lacks_dense(77000, 4160, true, false),
              "a prefix at or past the budget reads the quantized rows only");
        check(!kept_prefix_lacks_dense(0, 4160, true, false), "nothing kept: nothing to check");
        // TQFN_KV_GROW_REPLY: the reply's rows beyond the first 2048 are mapped while it is written
        check(reply_reserve_rows(16384, false) == 16384 && reply_reserve_rows(16384, true) == 2048 && reply_reserve_rows(200, true) == 200,
              "growing replies reserve their first 2048 rows (or max_tokens when smaller)");
        check(cached_sequence_rows(77744, reply_reserve_rows(16384, true), 131072) == 77744 + 2048 + 16 + 4096 &&
              cached_sequence_rows(77744, 16384, 131072) == 77744 + 16384 + 16 + 18432, "pi's 16384: 6160 rows past the prompt instead of 34832");
        check(reply_grow_rows(9000, 6, 8000, 10240, 131072) == 0, "room left: no growth");
        check(reply_grow_rows(10180, 6, 9000, 10240, 131072) == 10240 + 8192, "a step near the capacity grows it by 8192 rows");
        check(reply_grow_rows(10180, 6, 20, 10240, 131072) == 0, "the rest of the reply fits: no growth");
        check(reply_grow_rows(10180, 6, 100, 10240, 131072) == 10180 + 100 + 6 + 64, "never past what the request can still write");
        check(reply_grow_rows(131000, 6, 60, 131040, 131072) == 131072, "never past the slot context");
        check(reply_tokens_left(10180, 6, 10240) == 46 && reply_tokens_left(10230, 6, 10240) == 0, "a K/V that cannot grow: the reply stops before the capacity");
        for (size_t pos = 1000; pos < 20000; pos += 7) {  // a capped reply never writes past the capacity
            const size_t left = reply_tokens_left(pos, 6, 10240);
            check(left == 0 || pos + left + 6 < 10240, "capped steps stay inside the capacity");
        }
        // the same prompt again (kTail new tokens) runs as decode steps: its host K/V stays on the host
        check(!kv_back_for_prompt(64, 16384) && !kv_back_for_prompt(255, 16384) && kv_back_for_prompt(256, 16384) && kv_back_for_prompt(32000, 8192) &&
              !kv_back_for_prompt(4096, 128), "host K/V returns to the device only for a layer-major chunk");
        // the QSA score buffer: only the grouped scalar kernel allocates one (2 x V100, 16/2 heads: the tensor-core kernel)
        check(qsa_score_elem_bytes(true, true, false) == 0, "tensor-core QSA (sm_70 too) allocates no score buffer");
        check(qsa_score_elem_bytes(true, false, false) == 4 && qsa_score_elem_bytes(true, true, true) == 4,
              "the scalar kernel (heads it does not fit, or K/V pages left on the host) keeps fp32 scores");
        check(qsa_score_elem_bytes(false, false, true) == 0, "no QSA in the prompt: no score buffer");
        // #216: sm_70, tensor-core QSA, no host pages: main planned 8 bytes (chunk choice) and 4 (sized plan) for a buffer
        // never allocated; now 0. sm_80+ keeps its chunk choice's 8 bytes.
        check(tune_score_elem_bytes(false, qsa_score_elem_bytes(true, true, false)) == 0 && tune_score_elem_bytes(true, qsa_score_elem_bytes(true, true, false)) == 8,
              "the chunk choice drops the score buffer on sm_70 only");
        check(tqllm::prefill_arena_req(size_t(2600) << 20, 2048, 2048, 16, size_t(64) << 20, true, qsa_score_elem_bytes(true, true, false)) ==
              tqllm::prefill_arena_req(size_t(2600) << 20, 2048, 0, 16, size_t(64) << 20, false), "the arena of a tensor-core QSA prompt holds no scores");
    }
    check(keep_prefill_buffers(true, size_t(26) << 30) && !keep_prefill_buffers(false, size_t(26) << 30), "GB10 keeps the engine's prefill buffers between requests; discrete cards hand them to the banks");
    check(!keep_prefill_buffers(true, size_t(16) << 30), "GB10 below its 20 GB margin hands them back too");
    check(dense_pool_for(size_t(600) << 20, 256, 2048) == (size_t(600) << 20) && dense_pool_for(size_t(600) << 20, 256, 120) == 0 &&
          dense_pool_for(size_t(600) << 20, 0, 4096) == 0, "the dense FP16 pool only from --dense-min tokens (a short prompt keeps decode's memory)");
    check(layer_graphs(true, 12) && layer_graphs(true, 11), "unified memory (GB10) keeps the decode graphs");
    check(preload_all_experts(512, 512) && preload_all_experts(600, 512) && !preload_all_experts(168, 512) && !preload_all_experts(512, 0),
          "preload_all_experts identifies full banks");
    check(startup_preload_count(183, 256, true) == 183 && startup_preload_count(183, 256, false) == 0 &&
          startup_preload_count(300, 256, true) == 256 && startup_preload_count(512, 512, false) == 512 &&
          startup_preload_count(0, 256, true) == 0,
          "16 GB V100 / 5060 Ti (183/256 slots) preloads 183 experts at start-up when RAM-packed; host-tier/unified partial keeps 0");
    check(fast_accumulate(false, 256) && fast_accumulate(false, 8192) && !fast_accumulate(false, 255) && !fast_accumulate(true, 8192),
          "--exact off: prefill blocks (256+ rows) accumulate the dense FP16 GEMMs in fp16; decode blocks and --exact on keep fp32");
    {   // Unified RefillPolicy dispatcher across unified memory, --split, full-resident single card, and partial-resident single card
        const auto p_uni = select_refill_policy(false, true, true, true);
        const auto p_spl = select_refill_policy(true, false, false, true);
        const auto p_full = select_refill_policy(false, false, true, true);
        const auto p_v100 = select_refill_policy(false, false, false, false, 183, true);
        const auto p_sm86 = select_refill_policy(false, false, false, true, 183, true);
        const auto p_3090 = select_refill_policy(false, false, false, true, 220, false);
        check(!p_uni.slot_waits && !p_spl.slot_waits && p_full.slot_waits && p_v100.slot_waits && p_sm86.slot_waits && p_3090.slot_waits,
              "slot-level drip waits enabled on all single-card discrete GPUs (sm_70 and sm_80+)");
        check(p_sm86.eager_max == 24 && p_3090.eager_max == 55 && p_v100.eager_max == SIZE_MAX,
              "16 GB sm_86 caps eager_max at 24, 24 GB partial banks use quarter preload, and Volta loads full held set eagerly");
        check(!allow_idle_prefill(size_t(61) << 20) && allow_idle_prefill(size_t(512) << 20),
              "allow_idle_prefill skips idle answer prefill when free VRAM is below 256 MB headroom (e.g. 61 MB post-261K)");
        check(bank_tier_keep_bytes(false, true) == (size_t(256) << 20) && bank_tier_keep_bytes(false, false) == (size_t(256) << 20) &&
              bank_tier_keep_bytes(true, true) == (size_t(256) << 20) && bank_tier_keep_bytes(true, false) == (size_t(512) << 20),
              "bank_tier_keep_bytes keeps 256 MB on standard cards (avoiding 81 MB Turn-3 OOM) and 512 MB on partial small cards");
        check(in_place_rebuild_headroom(size_t(900) << 20) == (size_t(64) << 20) &&
              in_place_rebuild_headroom(size_t(32) << 20) == (size_t(32) << 20),
              "in_place_rebuild_headroom caps transient D2D copy headroom at 64 MB");
        {   const size_t per = size_t(1664) << 10;  // ~1.625 MB/slot on Qwen4-35B-A3B
            const size_t margin = size_t(256) << 20;
            // Turn-3: 3 banks lent with ~670 total slots -> layers 0 & 1 stay 256/256 full_bank, layer 2 takes remainder
            size_t avail = margin + 670 * per;
            int caps3[3] = {};
            for (int i = 0; i < 3; ++i) {
                const size_t rem = size_t(2 - i);
                caps3[i] = choose_tier_cap_slots(avail, margin, per, (1 + rem) * per, rem * 128 * per, 40, 256);
                avail -= size_t(caps3[i]) * per;
            }
            check(caps3[0] == 256 && caps3[1] == 256 && caps3[2] == 158,
                  "greedy water-fill keeps 2/3 Turn-3 banks at 256/256 full_bank instead of shaving all 3 evenly");
            // 34 borrowed layers with 31.5 * 256 slots: keeps early layers full_bank until remaining budget hits half/floor
            const int l0 = choose_tier_cap_slots(margin + size_t(31.5 * 256) * per, margin, per, 34 * per, 33 * 128 * per, 40, 256);
            const int tail5 = choose_tier_cap_slots(margin + 640 * per, margin, per, 5 * per, 4 * 128 * per, 40, 256);
            check(l0 == 256 && tail5 == 128,
                  "greedy water-fill preserves full banks on 34-layer long refills and shares evenly only in the final tail");
        }
        check(choose_tier_cap_slots(size_t(10) << 30, size_t(256) << 20, size_t(2) << 20, size_t(20) << 20, size_t(1000) << 20, 64, 256) == 256 &&
              choose_tier_cap_slots(size_t(1000) << 20, size_t(256) << 20, size_t(2) << 20, size_t(20) << 20, size_t(1000) << 20, 64, 256) == 64,
              "choose_tier_cap_slots fills layers to target while remaining pending layers fit half/floor, else shares evenly");
        const auto u = plan_refill(512, 10, p_uni);
        const auto f = plan_refill(512, 10, p_spl);
        const auto r = plan_refill(256, 10, p_full);
        const auto v = plan_refill(183, 12, p_v100);
        const auto s = plan_refill(177, 20, p_sm86);
        check(u.now == 512 && u.later == 0 && r.now == 256 && r.later == 0,
              "GB10 unified memory and full-resident 3090 banks reload all held experts for device maps / CUDA graphs");
        check(f.now == 1 && f.later == 511,
              "--split layer on a discrete card: a bank with a slot for every expert loads 1 now and queues 511 for inter-rank drip");
        check(v.now == 183 && v.later == 0 && s.now == 20 && s.later == 157 &&
              p_v100.max_prev_misses == UINT64_MAX && p_sm86.max_prev_misses == 2 && !p_v100.drain_on_done && p_sm86.drain_on_done,
              "16 GB V100 reloads full held experts eagerly without cold drip; 5060 Ti keeps 20/157 miss-gated drip");
    }
    check(reused_read_rows(false, 8192, 35924, 9216) == 8192 && reused_read_rows(false, 0, 35924, 9216) == 9216,
          "a restore reads at the snapshot's step, not this prompt's chunk (the first chunk's host prep must use the same rows)");
    check(split_prefill_chunk(31741, 16384) == 8192 && split_prefill_chunk(35924, 16384) == 9216 && split_prefill_chunk(67601, 16384) == 12288 &&
          split_prefill_chunk(120000, 16384) == 15360 && split_prefill_chunk(300000, 16384) == 16384 && split_prefill_chunk(3000, 16384) == 4096 &&
          split_prefill_chunk(31741, 2048) == 2048, "--split layer prompt chunk: ~sqrt(T / 2000) pipelined chunks, 4K .. the engine chunk");
    check(keep_drafting(kDraftTau, 0.8f) && !keep_drafting(kDraftTau, 0.7f) && keep_drafting(0.f, 0.1f),
          "MTP chain: another draft while the last one's probability reaches 0.75 (0.9 stopped the 32K answer at one draft in 46 % of steps)");
    check(layer_graphs(false, 8) && layer_graphs(false, 9), "RTX 3090 / 4090 (sm_86 / sm_89) keep the decode graphs");
    check(!layer_graphs(false, 12), "RTX 5090 (sm_120, PCIe) launches the kernels directly");
    // the pinned residual buffer of a multi-chunk prefill: pinned at start-up when the host easily holds it (pinning it per
    // request cost a 32K prompt 0.72 s of time to first token), else per request as before
    check(pin_residual_at_start(6 * GB, 125 * GB, 40 * GB, false), "3090 desktop, 125 GB RAM, 40 GB available: 6 GB pinned at start");
    check(!pin_residual_at_start(6 * GB, 109 * GB, 18 * GB, false), "pod, 18 GB available: pinned per request");
    check(!pin_residual_at_start(6 * GB, 48 * GB, 30 * GB, false), "48 GB machine: never more than a tenth of RAM pinned for it");
    check(!pin_residual_at_start(0, 125 * GB, 40 * GB, false), "single-chunk contexts need no buffer");
    // the buffer is filled only by a head whose chunks are below the layer-major minimum (kv_inline writes the MTP K/V per
    // chunk otherwise; ranks without the head run no MTP layer), so it is neither pinned at start nor allocated per request
    check(!prefill_residuals_on_host(true, kLayerMajorChunkMin) && !prefill_residuals_on_host(true, 8192), "layer-major chunks: MTP K/V inline, no host rows");
    check(!prefill_residuals_on_host(false, 8192) && !prefill_residuals_on_host(false, 128), "a rank without the head keeps no residual rows");
    check(prefill_residuals_on_host(true, 128), "a head with chunks below 256 would catch up from host rows");
    // GB10 (unified memory), Flash-Next 131K context: 4.3 GB beside 60 GB available is pinned at start (11-18: pinned in the
    // first 128K request it took 2.2 s of TTFT); with less than 20 GB left after it, per request
    check(pin_residual_at_start(size_t(4.3 * GB), 121 * GB, 60 * GB, true), "GB10, 60 GB available: the 131K buffer pinned at start");
    check(!pin_residual_at_start(6 * GB, 121 * GB, 24 * GB, true), "GB10, 24 GB available: 18 GB would be left, per request");
    // the prompt cache without --prompt-cache (owner 11-18: on where memory fits, --exact on too)
    check(prompt_cache_by_fit(false, false, true, 1, size_t(60 * GB), size_t(4.5 * GB)), "GB10, one slot, 60 GB available: on");
    check(prompt_cache_by_fit(false, false, true, 8, size_t(60 * GB), size_t(4.5 * GB)), "GB10, 8 slots x 4.5 GB beside 60 GB: on");
    check(!prompt_cache_by_fit(false, false, true, 1, size_t(24 * GB), size_t(4.5 * GB)), "GB10, 24 GB available: under 20 GB would be left, off");
    check(!prompt_cache_by_fit(false, false, true, 16, size_t(60 * GB), size_t(4.5 * GB)), "GB10, 16 slots x 4.5 GB: does not fit, off");
    check(prompt_cache_by_fit(false, false, false, 1, 0, size_t(4.5 * GB)), "discrete card: on (the kept sequence is the slot's own K/V)");
    check(prompt_cache_by_fit(true, true, true, 16, 0, size_t(9 * GB)) && !prompt_cache_by_fit(true, false, false, 1, 0, 0),
          "--prompt-cache on / off given: it wins");
    // host K/V for old positions: default on for discrete GPUs with VMM (RTX 3090, 256K: 52-56 -> 65-71 tok/s; <= 64K moves
    // nothing), off on unified memory (GB10: host and device are the same memory); TQFN_KV_HOST=0 / 1 forces it
    check(kv_host_on(nullptr, true, false), "3090 / 5090 with VMM: on by default");
    check(!kv_host_on(nullptr, true, true), "GB10 (unified memory): off by default");
    check(!kv_host_on(nullptr, false, false), "no VMM granule: plain allocations");
    check(!kv_host_on("0", true, false) && kv_host_on("1", true, true), "TQFN_KV_HOST=0 / 1 forces it");
    check(kv_host_on("auto", true, false) && !kv_host_on("auto", true, true) && kv_host_on("", true, false),
          "TQFN_KV_HOST=auto / empty keeps the GPU default (#224)");
    check(!kv_host_forced(nullptr) && !kv_host_forced("auto") && !kv_host_forced("") && kv_host_forced("0") &&
          kv_host_forced("1"), "only 0 / 1 force host K/V; auto leaves the load-time choice (#224)");
    // approximate tail skip (Strata's route-tail-skip): a token's assignments of rank R or lower are replaced by the token's
    // first choice with weight 0, resident or not, whatever the other rows route; never the first choice itself
    {
        const int topk = 4;  // two tokens x top-4: token 0 routes 1,2,3,4; token 1 routes 5,6,7,8
        const std::vector<int> routed{1, 2, 3, 4, 5, 6, 7, 8};
        const auto skip = tail_skip_targets(routed, topk, 3);  // R = 3: ranks 3 and 4 (0-based 2, 3) are skipped
        check(skip == std::vector<int>{-1, -1, 1, 1, -1, -1, 5, 5}, "ranks 3-4 go to the token's first choice");
        {  // per token: token 1's rank-3 expert 3 is skipped although token 0 ranks it 2nd, and a token's targets are the same
           // alone and in a block (verify stays batch-invariant: the text does not follow the draft count)
            const std::vector<int> blk{1, 3, 9, 4, 6, 7, 3, 2}, alone{6, 7, 3, 2};
            const auto b2 = tail_skip_targets(blk, topk, 3), b1 = tail_skip_targets(alone, topk, 3);
            check(b2[6] == 6 && std::equal(b1.begin(), b1.end(), b2.begin() + 4), "tail skip is per token, independent of the block");
        }
        std::vector<int> big(8 * topk); for (int i = 0; i < int(big.size()); ++i) big[size_t(i)] = i;
        const auto eight = tail_skip_targets(big, topk, 3);
        check(std::count(eight.begin(), eight.end(), -1) == 8 * 2, "an 8-token verify block skips too (the old rule stopped at 4 tokens)");
        check(tail_skip_targets(routed, topk, 0) == std::vector<int>(routed.size(), -1), "R = 0: off");
        // the same routed ids give the same targets on every call: the rule up to 11-29 skipped only non-resident experts, so
        // the same request twice on one server (2x 3090) answered differently once the banks held other experts
        check(tail_skip_targets(routed, topk, 3) == skip && tail_skip_targets(big, topk, 3) == eight,
              "tail skip is a function of the routed ids only (no residency, no host tier)");
        // the rule: --exact off skips at rank 8, --exact on never
        check(tail_skip_rank(true) == 0 && tail_skip_rank(false) == kTailSkipRank && kTailSkipRank == 8, "--exact off: R = 8; --exact on: off");
        check(tail_skip_rank(false, true) == 10 && tail_skip_rank(true, true) == 0 && tail_skip_rank(false, false) == 8, "--exact off: R = 10 with --split layer (no copies saved there, KLD 0.025 vs 0.066), R = 8 on one card");
        check(tail_skip_targets(std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, 10, tail_skip_rank(false, true)) == std::vector<int>{-1, -1, -1, -1, -1, -1, -1, -1, -1, 1}, "--split layer: only each token's 10th expert is skipped");
        check(tail_skip_targets(routed, topk, tail_skip_rank(true)) == std::vector<int>(routed.size(), -1), "--exact on: nothing skipped");
        check(tail_skip_rank(false, false, 8) == 0 && tail_skip_rank(false, true, 8) == 0 && tail_skip_rank(false, true, 9) == 0 && tail_skip_rank(false, false, 10) == 8 && tail_skip_rank(false, true, 10) == 10, "tail_skip_rank: topk < R never skips (8, split 9 -> 0), topk = 10 keeps R = 8 / 10");
        check(tail_skip_targets(std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8}, 8, tail_skip_rank(false, false, 8)) == std::vector<int>(8, -1), "topk = 8: all 8 routed experts kept");
        // a skipped assignment never becomes a CPU pool column, even when its target (the token's first choice) is missed; a
        // second column of the same (token, expert) is wasted CPU work and can pass the pool job's 64 columns
        check(cpu_column(false, true) && !cpu_column(true, true) && !cpu_column(true, false) && !cpu_column(false, false),
              "skipped: no CPU column; kept and missed: a CPU column");
        // the host tier's elastic chunks: a full 128K prompt's buffers + 2 GB of reserve; a long prompt keeps its buffers +
        // the full reserve, decode and one-chunk prompts the decode reserve
        const uint64_t G = uint64_t(1) << 30, rows = 8192, kv = 24576;
        check(prompt_host_bytes(131072, rows, kv, 32768) == 131072 * rows + 98304 * kv && prompt_host_bytes(32768, rows, kv, 32768) == 32768 * rows &&
              prompt_host_bytes(131072, rows, kv, 0) == 131072 * rows, "prompt host bytes: rows + the K/V tail past 32K");
        {   // Qwen4 at 64K, 11 attention layers: K/V 2,048 bytes and index keys 512 bytes a row and layer. A short prompt with the
            // default reply allocates all 65,536 rows on the host, and the index mirror needs 2 GiB left after them
            const uint64_t kv_row = 11 * 2048, ik_row = 11 * 512, n = cached_sequence_rows(200, 32768, 65536), took = n * (kv_row + ik_row);
            const uint64_t before = host_tier_keep(false, 0), after = before + sequence_host_bytes(n, kv_row, ik_row, 0);
            check(n == 65536 && !tqllm::host_ram_fits(size_t(n * ik_row), size_t(before - n * kv_row)) && after - took >= 2 * G,
                  "the tier leaves a request its K/V and index keys on the host, with 2 GiB to spare");
            // a long prompt: prompt_host has the K/V past kv_keep, so only the first rows' K/V and the index keys are added
            const uint64_t t = 100000, tail = prompt_host_bytes(t, rows, kv_row, 16384) - t * rows;
            check(sequence_host_bytes(t, kv_row, ik_row, tail) == 16384 * kv_row + t * ik_row && sequence_host_bytes(100, 10, 0, 5000) == 0,
                  "no K/V row is counted twice");
        }
        check(tile_full_banks(true, false, false, true) && !tile_full_banks(true, true, false, true) && !tile_full_banks(false, false, false, true) &&
              !tile_full_banks(true, false, true, true) && !tile_full_banks(true, false, false, false),
              "full banks are tiled once: never when the host tier filled them tiled");
        check(host_tier_chunks(G * 3) == 10 && host_tier_chunks(0) == 4 && host_tier_chunks(G * 3, true) == 0, "elastic chunks: buffers + 2 GB in 512 MB chunks; 0 under --split layer");
        check(warm_host_tier(24569, 24576) && !warm_host_tier(8441, 24576) && warm_host_tier(12288, 24576) && !warm_host_tier(12287, 24576) &&
              warm_host_tier(7313, 10240) && warm_host_tier(8606, 10240) && !warm_host_tier(0, 0),
              "the tier is filled at start when it holds at least 50 % of the experts (64 GB & tight WSL 2 yes, 31 GB SATA no)");
        check(host_tier_keep(true, G) == G + kHostTierReserve && host_tier_keep(false, G) == kHostTierDecodeReserve,
              "a long prompt keeps its buffers + the reserve; decode the decode reserve");
    }
    // np 10 / 12 with pinned per-layer slots: every layer at least sequences x topk, total unchanged (11-05)
    {
        std::vector<int> caps = {60, 80, 200, 180, 90, 150};  // total 760, avg 126
        const auto lifted = lift_layer_floor(caps, 100, 512);
        int tot = 0, lo = 1 << 30; for (int c : lifted) { tot += c; lo = std::min(lo, c); }
        check(tot == 760 && lo >= 100, "np 10: every layer at least 100 slots, total kept");
        check(batch_drafts(10, 3, 10, 60, 512) == -1 && batch_drafts(10, 3, 10, lo, 512) == 0, "np 10 batches one row per slot instead of stepping one slot at a time");
        check(lift_layer_floor(caps, 200, 512) == std::vector<int>(6, 126) || [&] { auto x = lift_layer_floor(caps, 200, 512); int t = 0; for (int c : x) t += c; return t == 760; }(), "floor above the average: uniform split");
        check(lift_layer_floor(caps, 0, 512) == caps, "one sequence: caps unchanged");
        const auto big = lift_layer_floor({300, 20, 300}, 40, 512);
        check(big[1] == 40 && big[0] + big[2] == 580, "the slots come from the largest layers");
    }
    {   // CPU miss pool: --exact off alone starts it, and then it must read the pinned copy (11-06 np 8: 68 / 70 vs 76 / 77)
        check(cpu_miss_threads(-1, false, 32, false, true) == 15 && cpu_miss_threads(-1, true, 32, false, true) == 0 &&
              cpu_miss_threads(14, true, 32, false, true) == 14, "pool threads: env wins, --exact off min(15, cores / 2 - 1), --exact on none");
        if (kCpuMissPoolBuilt) check(cpu_pool_reads_packed(-1, false, 32), "--exact off without TQFN_CPU_MISS: the pool reads the pinned packed experts");
        check(!cpu_pool_reads_packed(-1, true, 32) && !cpu_pool_reads_packed(0, false, 32), "no pool, no packed view");
        check(cpu_miss_threads(-1, false, 4, false, true) == 1, "small CPU: at least one thread");
        // G2 (11-13): a small card with --np > 1 runs no pool; one request keeps it; TQFN_CPU_MISS still wins
        check(cpu_miss_threads(-1, false, 32, true, true) == 0 && cpu_miss_threads(-1, false, 32, false, true) == 15 &&
              cpu_miss_threads(6, false, 32, true, true) == 6, "small card, several requests: no CPU expert pool unless asked");
        if (kCpuMissPoolBuilt) check(!cpu_pool_reads_packed(-1, false, 32, true) && cpu_pool_reads_packed(-1, false, 32, false), "the packed view follows the pool");
        // experts read from the GGUF on demand (a host tier): no pool unless asked (its jobs would read the GGUF mapping from
        // the drive), and the draft plan then keeps the adaptive block
        check(cpu_miss_threads(-1, false, 32, false, true, true) == 0 && cpu_miss_threads(6, false, 32, false, true, true) == 6,
              "host tier: no CPU expert pool unless TQFN_CPU_MISS asks");
        check(!cpu_pool_reads_packed(-1, false, 32, false, true), "host tier: no packed view");
        // one sequence on a 24 GB-class card: no pool unless TQFN_CPU_MISS asks (.77: no gain; .188: the fault's trigger);
        // several sequences there and small cards keep their rules
        check(cpu_miss_threads(-1, false, 32, false, true, false, true) == 0 && cpu_miss_threads(6, false, 32, false, true, false, true) == 6 &&
              cpu_miss_threads(-1, false, 32, false, true, false, false) == 15, "big card, one sequence: no pool unless asked; several: the pool");
        check(sequence_drafts(3, false, -1, 32, false, false, false).adaptive, "big card, one sequence, --exact off: the adaptive block (no pool)");
        check(sequence_drafts(3, false, -1, 32, false, false, true).adaptive && sequence_drafts(3, false, -1, 32, false, false, true).drafts == 5,
              "host tier, --exact off: adaptive block, up to 5 drafts");
        // 11-18: the pool's kernels are x86 AVX2; on arm64 (GB10) --exact off alone must not start it (every request failed)
#if defined(__x86_64__)
        check(cpu_miss_threads(-1, false, 20) == 9, "x86: --exact off starts the pool");
#else
        check(cpu_miss_threads(-1, false, 20) == 0 && !cpu_pool_reads_packed(-1, false, 20), "arm64: --exact off runs no CPU pool (AVX2 kernels only)");
#endif
        check(cpu_miss_threads(4, false, 20, false, false) == 4, "TQFN_CPU_MISS set: asked for even without the kernels (the pool then refuses)");
    }
    {   // --np limit: 128 only when the manifest pins every expert resident (slots=512), else 16
        check(np_max(false, 512, 512) == 128, "slots=512 (every expert resident): up to --np 128");
        check(np_max(true, 512, 512) == 16 && np_max(false, 511, 512) == 16 && np_max(false, 150, 512) == 16, "slots=auto or fewer than 512: up to --np 16");
        for (int np = 17; np <= 128; ++np) check(np <= np_max(false, 512, 512) && np > np_max(true, 512, 512), "np 17-128: resident serves, not resident refuses");
        check(np_max(false, 256, 256) == 128 && np_max(false, 384, 512) == 16, "the model's expert count decides, not 512");
    }
    {   // layer graphs: up to 1024 / topk rows with every expert resident (device maps), 8 otherwise; more rows run eager
        check(graph_rows_max(10) == 102 && graph_rows_max(8) == 128 && graph_rows_max(0) == 1024, "device maps: 1024 / topk rows");
        check(layer_graph_rows(true, 10) == 64 && kBatchRowsMax == 512, "layer graphs capped at 64 rows");
        for (int n = 1; n <= 64; ++n)
            check(device_maps(n, 10, 512, 512, true) && !reads_routes_for_waves(false, true, n, 10, 512, true),
                  "every expert resident: " + std::to_string(n) + " rows build their maps on the device, no readback");
        check(!device_maps(graph_rows_max(10) + 1, 10, 512, 512, true), "past 1024 assignments with dedup: host maps");
        check(device_maps(kBatchRowsMax, 8, 512, 512, true, false) && !device_maps(kBatchRowsMax + 1, 8, 512, 512, true, false),
              "without dedup: device maps reach kBatchRowsMax");
        check(!device_maps(2, 10, 150, 512, true) && reads_routes_for_waves(false, false, 16, 10, 150, true), "a partial bank keeps the host maps");
        // MTP wide-copy catch-up (e.g. 16 accepted tokens on a 64-slot MTP bank, topk 8) must trigger waves when >64 distinct experts route
        check(!device_maps(16, 8, 64, 256, true) && reads_routes_for_waves(false, false, 16, 8, 64, true),
              "wide MTP verify block on a 64-slot bank reads routes for waves");
        {
            std::vector<int> wide80(128);
            for (int i = 0; i < 128; ++i) wide80[size_t(i)] = i % 80;
            check(layer_takes_waves(wide80, 16, 8, 64, true), "wide MTP verify block (>64 distinct on 64-slot bank) takes waves");
            std::vector<int> fit48(128);
            for (int i = 0; i < 128; ++i) fit48[size_t(i)] = i % 48;
            check(!layer_takes_waves(fit48, 16, 8, 64, true), "wide MTP verify block (<=64 distinct on 64-slot bank) keeps split path");
        }
        check(!device_maps(4, 10, 512, 512, false) && device_maps(1, 10, 512, 512, false), "prompt chunks keep the host maps");
        check(device_maps(16, 8, 256, 256, false, true, true) && device_maps(128, 8, 256, 256, false, true, true) &&
              !device_maps(129, 8, 256, 256, false, true, true),
              "fast_short enables device maps for short prompt chunks <= 128 rows");
        check(!device_maps(graph_rows_max(10) + 1, 10, 512, 512, true), "past 1024 assignments with dedup: host maps");
        check(device_maps(kBatchRowsMax, 8, 512, 512, true, false) && !device_maps(kBatchRowsMax + 1, 8, 512, 512, true, false),
              "without dedup: device maps reach kBatchRowsMax");
    }
    {   // batched attention workspace (Flash-Next: 24 heads x 256): within 64 MB, else the per-sequence path (blocks of 64 MB)
        check(attention_multi_fits(64, 24, 256, 2048), "64 rows below the indexer budget (2,048): batched");
        check(!attention_multi_fits(64, 24, 256, 131072) && !attention_multi_fits(4, 24, 256, 131072) && attention_multi_fits(1, 24, 256, 131072), "128K without an indexer: 4+ rows take the per-sequence path (one row: 25 MB)");
        check(attention_multi_fits(8, 24, 256, 8192) && !attention_multi_fits(8, 24, 256, 65536), "8 rows: batched to ~16K, not at 64K");
    }
    {   // StepUndo: a captured step that failed after swapping the GDN buffers, advancing len and making a first-use buffer
        struct Rec { std::unique_ptr<int> history, history2, state, state2; int last_n = 3, channels = 8; } r;
        r.history = std::make_unique<int>(1); r.history2 = std::make_unique<int>(2); r.state = std::make_unique<int>(3);
        int len = 40; std::unique_ptr<int> ple;
        const int * h0 = r.history.get(), * h1 = r.history2.get(), * s0 = r.state.get();
        StepUndo<std::unique_ptr<int>> undo;
        undo.swapped(r.history, r.history2); undo.swapped(r.state, r.state2); undo.value(r.last_n); undo.value(len); undo.first_use(ple);
        std::swap(r.history, r.history2);                                        // the conv history swap
        r.state2 = std::make_unique<int>(4); std::swap(r.state, r.state2);       // state2 made on first use, then the swap
        r.last_n = 7; len += 7; ple = std::make_unique<int>(5);
        undo.restore();
        check(r.history.get() == h0 && r.history2.get() == h1, "rerun: history buffers back in place");
        check(r.state.get() == s0 && !r.state2, "rerun: state back, the first-use second buffer dropped");
        check(r.last_n == 3 && len == 40 && !ple, "rerun: lengths back, the first-use PLE buffer dropped (made again, zeroed)");
        StepUndo<std::unique_ptr<int>> none; none.swapped(r.history, r.history2); none.value(len); none.restore();
        check(r.history.get() == h0 && len == 40, "a step that changed nothing: restore keeps it");
    }
    {   // TQFN_CPU_MISS: its value when set, -1 when unset
        unsetenv("TQFN_CPU_MISS"); check(cpu_miss_env() == -1, "TQFN_CPU_MISS unset: -1");
        setenv("TQFN_CPU_MISS", "6", 1); check(cpu_miss_env() == 6, "TQFN_CPU_MISS=6: 6");
        setenv("TQFN_CPU_MISS", "0", 1); check(cpu_miss_env() == 0, "TQFN_CPU_MISS=0: 0 (pool off)");
        unsetenv("TQFN_CPU_MISS");
    }
    {   // the built-in Flash-Next routing profiles (manifests without layer_slots, e.g. Unsloth / Qwen4-35B-A3B files)
        const std::string prof = flashnext_layer_profile(48, 512);
        int n = prof.empty() ? 0 : 1; for (char ch : prof) n += ch == ',';
        check(n == 48, "Flash-Next 48x512 profile: one entry per layer");
        const std::string prof40 = flashnext_layer_profile(40, 256);
        std::vector<int> caps40;
        for (size_t at = 0; at < prof40.size();) {
            const size_t e = std::min(prof40.find(',', at), prof40.size());
            caps40.push_back(std::stoi(prof40.substr(at, e - at)));
            at = e + 1;
        }
        check(caps40.size() == 40, "Qwen4-35B-A3B 40x256 profile: one entry per layer");
        bool valid40 = caps40.size() == 40;
        for (int c : caps40) valid40 = valid40 && c >= 1 && c <= 256;
        check(valid40 && caps40[0] > caps40[19] && caps40[14] > caps40[24] && caps40[39] > caps40[19],
              "Qwen4-35B-A3B 40x256 profile: valid range and high-entropy layers (0, 14, 39) above low-entropy (19, 24)");
        for (const int s : {96, 128, 148, 160, 192}) {
            const auto sc = scale_layer_slots(caps40, s, 256);
            long sum = 0; int lo = 1 << 30, hi = 0;
            for (int c : sc) { sum += c; lo = std::min(lo, c); hi = std::max(hi, c); }
            check(std::abs(sum - long(s) * 40) <= 40 && lo >= verify_slot_min(5, 8) && hi <= 256 && sc[0] > sc[19],
                  "40x256 profile scaled to " + std::to_string(s) + ": budget kept, above top-8 verify floor, shape kept");
        }
        const auto all40 = scale_layer_slots(caps40, 256, 256);
        check(*std::min_element(all40.begin(), all40.end()) == 256, "40x256 profile at slots=256: every layer keeps all 256");
        for (int r = 0; r < 2; ++r) {
            std::vector<bool> owned(40, false);
            for (size_t l = size_t(r) * 20; l < size_t(r + 1) * 20; ++l) owned[l] = true;
            const auto mine = scale_owned_layer_slots(caps40, owned, 192, 256);
            long got = 0; for (size_t l = size_t(r) * 20; l < size_t(r + 1) * 20; ++l) got += mine[l];
            check(std::abs(got - 192L * 20) <= 20, "40x256 split rank keeps its own 20 x 192 slot budget");
        }
        check(std::string(flashnext_layer_profile(40, 512)).empty() && std::string(flashnext_layer_profile(48, 256)).empty(),
              "other shapes return empty profile");
    }
    {   // small-VRAM detection decoupled from slots_auto, small-card kv_host_keep default, and CpuMissPool format check
        const size_t MiB = size_t(1) << 20, GiB = size_t(1) << 30;
        check(is_small_card(13 * GiB, 16311 * MiB, true, true, 128, 256), "16 GB card slots=auto: small card");
        check(is_small_card(13 * GiB, 16311 * MiB, true, false, 148, 256), "16 GB card manual slots=148: small card (decoupled from slots_auto)");
        check(!is_small_card(13 * GiB, 16311 * MiB, true, false, 256, 256), "16 GB card all experts pinned resident: not small card");
        check(!is_small_card(13 * GiB, 16311 * MiB, false, true, 128, 256), "unified / hot-cold ineligible: not small card");
        check(!is_small_card(21 * GiB, 24576 * MiB, true, true, 128, 512) && !is_small_card(21 * GiB, 24576 * MiB, true, false, 160, 512),
              "24 GB card with 21 GiB free: not small card");
        check(is_small_card(14 * GiB, 24576 * MiB, true, false, 148, 512), "24 GB card with <16 GiB free: small card");
        check(default_kv_host_keep(false) == 32768 && default_kv_host_keep(true) == 16384,
              "kv_host_keep default: 16384 on small cards, 32768 otherwise");
        check(default_kv_host_keep(true, "32768") == 32768 && default_kv_host_keep(false, "8192") == 8192 && default_kv_host_keep(true, "0") == 0,
              "explicit TQFN_KV_HOST_KEEP env overrides default");
        check(cpu_miss_supports_type(21) && cpu_miss_supports_type(18) && cpu_miss_supports_type(20) && cpu_miss_supports_type(302) && cpu_miss_supports_type(306),
              "CpuMissPool supports standard GGUF quant types and GGML_TQT (306)");
        check(cpu_miss_auto_type(21) && cpu_miss_auto_type(18) &&
              cpu_miss_auto_type(8, true) && !cpu_miss_auto_type(8, false) &&
              cpu_miss_auto_type(20, true) && !cpu_miss_auto_type(20, false) &&
              cpu_miss_auto_type(23, true) && !cpu_miss_auto_type(23, false) &&
              !cpu_miss_auto_type(306) && !cpu_miss_auto_type(335),
              "GGML_TQT (306) and Volta (!mma) Q8_0/IQ4_NL/IQ4_XS keep adaptive 5 drafts by default");
        check(!cpu_miss_supports_type(307) && !cpu_miss_supports_type(308) && !cpu_miss_supports_type(320) && !cpu_miss_supports_type(330) && !cpu_miss_supports_type(334) && !cpu_miss_supports_type(341) &&
              !cpu_miss_supports_type(342) && !cpu_miss_supports_type(343) && !cpu_miss_supports_type(346) && !cpu_miss_supports_type(380) && !cpu_miss_supports_type(383) && !cpu_miss_supports_type(386) && !cpu_miss_supports_type(1023) && !cpu_miss_supports_type(1024) &&
              !cpu_miss_supports_type(350) && !cpu_miss_supports_type(358) && !cpu_miss_auto_type(350, true) &&
              !cpu_miss_auto_type(361, true) && !cpu_miss_supports_type(-1),
              "CpuMissPool excludes TQT2/TQT3/FNT/FITQ/FITQ2 types");
        for (int t = 361; t <= 377; ++t) {
            check(!cpu_miss_supports_type(t), "CpuMissPool excludes all internal FITQ2 types (361..377)");
        }
        check(cpu_miss_threads(8, false, 32, false, true, false, false, false) == 0,
              "unsupported trunk format: CPU miss pool stays off even with TQFN_CPU_MISS=8");
        check(cpu_miss_threads(-1, false, 32, false, true, false, false, true, false) == 0,
              "TQT (trunk_cpu_auto=false) with TQFN_CPU_MISS unset: pool stays off by default");
        check(cpu_miss_threads(7, false, 32, false, true, false, false, true, false) == 7,
              "TQT (trunk_cpu_auto=false) with explicit TQFN_CPU_MISS=7: pool runs with 7 threads");
        check(!cpu_pool_reads_packed(8, false, 32, false, false, false, false),
              "unsupported trunk format: no packed view for CPU pool");
        check(!cpu_pool_reads_packed(-1, false, 32, false, false, false, true, false),
              "TQT with TQFN_CPU_MISS unset: no packed view for CPU pool");
        const DraftPlan unsup = sequence_drafts(3, false, 8, 32, false, true, false, false);
        check(unsup.drafts == 5 && unsup.adaptive,
              "unsupported trunk format with TQFN_CPU_MISS=8: keeps adaptive 5 drafts (no unwarranted throttle to 3)");
        const DraftPlan tqt_auto = sequence_drafts(3, false, -1, 32, false, true, false, true, false);
        check(tqt_auto.drafts == 5 && tqt_auto.adaptive,
              "TQT with TQFN_CPU_MISS unset: keeps adaptive 5 drafts");
        const DraftPlan sup = sequence_drafts(3, false, 8, 32, false, true, false, true, false);
        check(sup.drafts == 3 && !sup.adaptive,
              "TQT on small card with explicit TQFN_CPU_MISS=8: keeps 3-draft 4-row pool cap");
    }
    {   // drafter pick: DFlash2 warm-up, MTP warm-up, then the faster one, with a probe of the other every kPickEvery steps
        DrafterPick p; std::vector<int> used;
        for (int s = 0; s < 64; ++s) { const int w = pick_drafter(p); used.push_back(w); drafter_done(p, w, w ? 3 : 6, 0.025); }
        check(used[0] == 0 && used[kPickWarm] == 1, "warm-up: DFlash2 first, then MTP");
        int mtp = 0; for (int s = 2 * kPickWarm; s < 64; ++s) mtp += used[size_t(s)];
        check(mtp == 2 * kPickProbe, "code-like rates: DFlash2 drafts, MTP only on probes");
        DrafterPick q; int d = 0;
        for (int s = 0; s < 64; ++s) { const int w = pick_drafter(q); if (s >= 2 * kPickWarm && !w) ++d; drafter_done(q, w, w ? 3 : 2, 0.025); }
        check(d == 2 * kPickProbe, "prose-like rates: MTP drafts, DFlash2 only on probes");
        DrafterPick r; for (int s = 0; s < 8; ++s) drafter_done(r, pick_drafter(r), 5, 0.025);
        for (int s = 0; s < 40; ++s) { const int w = pick_drafter(r); drafter_done(r, w, w ? 5 : 1, 0.025); }
        check(pick_drafter(r) == 1 || r.step % kPickEvery >= kPickEvery - kPickProbe, "DFlash2 falling behind mid-request: MTP takes over");
        check(request_uses_dflash(true, true, 0.f) && !request_uses_mtp(true, true, 0.f), "both loaded, greedy: DFlash2 alone");
        check(!request_uses_dflash(true, true, 1.f) && request_uses_mtp(true, true, 0.6f), "both loaded, sampled: MTP alone");
        check(request_uses_dflash(true, false, 1.f) && request_uses_mtp(false, true, 0.f) && !request_uses_mtp(true, false, 0.f),
              "one drafter loaded: it drafts every request");
    }
    {   // side branches: one sequence on device maps only
        check(side_branches(true, false, false, false), "device maps, one sequence: side branches");
        check(!side_branches(false, false, false, false), "host maps (a card that streams experts): none");
        check(!side_branches(true, true, false, false) && !side_branches(true, false, true, false) && !side_branches(true, false, false, true),
              "several sequences, a prefill sink or --split experts: none");
        check(!side_branches(true, false, false, false, true), "weights whose kernels share one scratch: none");
        // the MTP catch-up after a step only when something drafts
        check(!mtp_after_step(0, false), "drafts=0 without DFlash2: no MTP catch-up per step");
        check(mtp_after_step(1, false) && mtp_after_step(3, false) && mtp_after_step(0, true), "drafting servers keep it");
    }
    {   // layer-major prefill without a pack: the bank only while the routed experts fit, else streamed (on-demand GGUF)
        check(!prefill_through_bank(true, false, true, 10, 200), "pack: only resident experts through the bank");
        check(prefill_through_bank(false, false, true, 512, 512) && prefill_through_bank(false, false, false, 512, 512), "no pack, no host blocks (all resident): the bank");
        check(prefill_through_bank(false, true, true, 180, 206), "on demand, routed experts fit the bank: the bank (short prompts unchanged)");
        check(!prefill_through_bank(false, true, true, 512, 206), "on demand, 28K prompt routing to every expert: streamed, not 'active set exceeds slots'");
        check(!prefill_through_bank(false, true, false, 10, 206), "on demand, borrowed layer (no bank): streamed");
    }
    {   // reply timings: drafts offered are the drafts the steps verified, not steps x the most MTP drafts (5): steps of an
        // adaptive MTP stop, a copy draft and a DFlash2 block of 15, tallied and reported as spec_advance/spec_finish do
        struct { uint64_t steps_ = 0, toks_ = 0, offered_ = 0, decode_us_ = 700, prefill_us_ = 50; std::array<uint64_t, 17> taken_{}; } s;
        const int block[] = {5, 2, 1, 1, 3, 4, 15}, kept[] = {5, 1, 2, 1, 1, 5, 13};  // drafts verified, tokens committed
        for (int i = 0; i < 7; ++i) count_step(s, size_t(block[i]), kept[i]);
        uint64_t st[5] = {};
        reply_timings(st, s);
        check(st[0] == 7 && st[1] == 31 && st[2] == 21 && st[3] == 700 && st[4] == 50, "timings: steps 7, 31 drafts offered, 21 accepted (steps x 5 read 35)");
        check(st[2] <= st[1], "accepted drafts never exceed the drafts offered (a DFlash2 block of 15 included)");
        check(s.taken_[1] == 3 && s.taken_[5] == 2 && s.taken_[13] == 1, "steps by tokens kept (LEDGER decode steps)");
    }
    {   // turn chunks (--prompt-cache, chat prompts): the chunks of a prompt's prefix do not depend on what follows it, so a
        // turn resumed at a kept message start reads what a cold read of the same prompt reads
        const uint32_t S = 7;
        std::vector<uint32_t> p(5000, 1);
        p[0] = S; p[100] = S; p[1500] = S; p[3000] = S; p[4990] = S;  // starts before kTurnMin do not split
        const auto st = turn_starts(p, S);
        check(st == std::vector<int>({1500, 3000, 4990}), "message starts from kTurnMin on");
        check(turn_starts(p, ~0u).empty() && !turn_prompt(p, ~0u), "unknown message-start token: no starts, no chat prompt");
        check(turn_prompt(p, S) && !turn_prompt(std::vector<uint32_t>(10, 1), S), "a chat prompt holds the message-start token");
        auto chunks = [](const std::vector<int> & s, int from, int P, int ch) {
            std::vector<int> e; for (int b = from; b < P; b = e.back()) e.push_back(turn_chunk_end(s, b, P, ch)); return e; };
        check(chunks(st, 0, 5000, 1024) == std::vector<int>({1024, 1500, 2524, 3000, 4024, 4990, 5000}), "the grid restarts at every message start");
        check(chunks(st, 3000, 5000, 1024) == std::vector<int>({4024, 4990, 5000}), "resumed at a message start: the cold read's chunks from there");
        check(turn_kept_at(st, 0) == 4990 && turn_kept_at(st, 4990) == 0 && turn_kept_at({}, 0) == 0, "state kept at the last message start past the resume point");
        // the next turn, its reply sent back with or without the reasoning: both share the kept generation prompt
        for (const int reply : {40, 400}) {
            std::vector<uint32_t> next(p.begin(), p.begin() + 4991); next.resize(size_t(4991 + reply), 2); next.resize(size_t(4991 + reply + 600), 3);
            next[size_t(4991 + reply)] = S; next.back() = S;  // the user's message, then the new generation prompt
            check(reusable_prefix(p, 4990, next) == 4990, "the next turn resumes at the kept message start");
            const auto st2 = turn_starts(next, S);
            const auto cold = chunks(st2, 0, int(next.size()), 1024);
            std::vector<int> head; for (int e : cold) if (e <= 4990) head.push_back(e);
            check(head == std::vector<int>({1024, 1500, 2524, 3000, 4024, 4990}), "the longer prompt's chunks up to the kept start are the first prompt's");
            std::vector<int> tail; for (int e : cold) if (e > 4990) tail.push_back(e);
            check(tail == chunks(st2, 4990, int(next.size()), 1024), "resumed there: the cold read's chunks from there");
            check(turn_kept_at(st2, 4990) == int(next.size()) - 1, "and keeps its own generation prompt");
            // idle prefill (prefill_ahead): the answer's message as sent back plus the next message start, read from the
            // kept generation prompt, keeps its state at that start; the next prompt resumes there with the cold chunks
            const int user_at = 4991 + reply;
            std::vector<uint32_t> ahead(next.begin(), next.begin() + user_at + 1);
            const auto sa = turn_starts(ahead, S);
            check(reusable_prefix(p, 4990, ahead) == 4990 && turn_kept_at(sa, 4990) == user_at, "idle prefill: kept at the next message start");
            std::vector<int> mid; for (int e : cold) if (e > 4990 && e <= user_at) mid.push_back(e);
            check(chunks(sa, 4990, user_at + 1, 1024) == [&] { auto m = mid; m.push_back(user_at + 1); return m; }(), "idle prefill: the answer's chunks are the cold read's");
            check(reusable_prefix(ahead, user_at, next) == user_at && chunks(st2, user_at, int(next.size()), 1024) == [&] {
                      std::vector<int> t; for (int e : cold) if (e > user_at) t.push_back(e); return t; }(), "the next request resumes at it with the cold read's chunks");
        }
        // random prompts: every message start splits the chunks, so each prefix up to a start reads alike in any longer prompt
        uint32_t r = 12345; auto rnd = [&r] { r = r * 1103515245u + 12345u; return (r >> 8) & 0xffff; };
        bool same = true;
        for (int trial = 0; trial < 200 && same; ++trial) {
            std::vector<uint32_t> q(size_t(1200 + rnd() % 40000), 1);
            for (size_t i = 0; i < q.size(); i += 1 + rnd() % 9000) q[i] = S;
            const int ch = 256 << (rnd() % 7);
            const auto s = turn_starts(q, S);
            const auto all = chunks(s, 0, int(q.size()), ch);
            for (const int at : s) {
                std::vector<int> ref; for (int e : all) if (e > at) ref.push_back(e);
                same = same && chunks(s, at, int(q.size()), ch) == ref;
                same = same && std::find(all.begin(), all.end(), at) != all.end();  // every message start ends a chunk
            }
            for (size_t i = 1; i < all.size(); ++i) same = same && all[i] - all[i - 1] <= ch;
        }
        check(same, "random prompts: resumed at any message start, the chunks are the cold read's; no chunk exceeds the grid");
        {   // short chunks as kTurnStep-row decode steps from the chunk's start, long ones whole: the same pieces cold and resumed
            const std::vector<int> s = {1500, 1520, 3000, 3010};  // a 20-token message, a long one, the generation prompt
            auto pieces = [&](int from, int P, int ch) { std::vector<int> e; for (int b = from; b < P; b = e.back()) e.push_back(turn_piece_end(s, b, P, ch)); return e; };
            const auto all = pieces(0, 3014, 1024);
            const std::vector<int> want = {1024, 1500, 1508, 1516, 1520, 2544, 3000};
            check(std::vector<int>(all.begin(), all.begin() + 7) == want, "a 20-token message in 8-row steps; a long one in grid chunks, its 456-token remainder whole");
            check(all.back() == 3014 && all[all.size() - 2] == 3010 && all[all.size() - 3] == 3008, "the generation prompt in 8-row steps");
            check(pieces(3000, 3014, 1024) == std::vector<int>({3008, 3010, 3014}), "resumed at a message start: the cold read's pieces from there");
            check(turn_has_long(s, 0, 3014) && turn_has_long(s, 1520, 3014) && !turn_has_long(s, 3000, 3014) && !turn_has_long(s, 1500, 1520),
                  "a layer-major chunk when a message part has kTurnShort tokens or more");
        }
        check(turn_min_chunk(5) == 256 && turn_min_chunk(300) == 512 && turn_min_chunk(2047) == 2048 && turn_min_chunk(9000) == 2048,
              "a short new part plans its own rows (256-token steps), from 2048 the usual floor");
        check(prefill_min_chunk(1024, 66284, true) == 1024 && prefill_min_chunk(4096, 66284, true) == 2048 &&
                  prefill_min_chunk(512, 300, true) == 512 && prefill_min_chunk(1024, 66284, false) == 1024 && prefill_min_chunk(8192, 9000, false) == 2048,
              "the prefill floor: a configured chunk below 2048 is kept for chat and plain prompts, larger ones floor at 2048");
        {   // one long message, then the same message with more text pasted in: the second kept state (turn_grid_kept_at)
            const int G = 8192, gen = 31738;  // a 31.7K-token message, its generation prompt at 31738
            const std::vector<int> s1 = {gen};
            check(turn_grid_kept_at(s1, 0, gen, G) == 24576, "kept at the message's last grid boundary before the generation prompt");
            check(turn_grid_kept_at(s1, 24576, gen, G) == 0 && turn_grid_kept_at({}, 0, 5000, G) == 0 && turn_grid_kept_at({}, 0, 8192, G) == 0,
                  "nothing past the resume point, nothing in a message without an inner boundary");
            check(turn_grid_kept_at({1500, 3000}, 0, 3000, 1024) == 2524 && turn_grid_kept_at({1500, 3000}, 0, 2524, 1024) == 0,
                  "boundaries count from the message's own start");
            auto chunks = [](const std::vector<int> & s, int from, int P, int ch) {
                std::vector<int> e; for (int b = from; b < P; b = e.back()) e.push_back(turn_chunk_end(s, b, P, ch)); return e; };
            bool same = true;
            for (int longer : {gen + 1, gen + 5000, 67598, 120000}) {  // the longer message's generation prompt
                const std::vector<int> s2 = {longer};
                const auto cold = chunks(s2, 0, longer + 3, G), resumed = chunks(s2, 24576, longer + 3, G);
                same = same && std::find(cold.begin(), cold.end(), 24576) != cold.end()
                       && std::vector<int>(std::find(cold.begin(), cold.end(), 24576) + 1, cold.end()) == resumed;
            }
            check(same, "a longer version of the message: its cold read ends a chunk at the kept boundary and continues as the resumed read");
            {   // #241 r4: one message growing turn by turn (each prompt = the last one's text + more + a new question), grid
                // 24576 (RTX 5080). Each turn resumes at the grid state the last one kept, when it is below the shared text;
                // a read resumed exactly at its last boundary keeps that state again (it kept none: 60.6K read afresh)
                const int G5 = 24576;
                int kept = 0;
                std::vector<int> reused;
                for (int gen5 : {14700, 29800, 45200, 60600, 91400}) {
                    const int from = kept > 0 && kept < gen5 ? kept : 0;
                    reused.push_back(from);
                    kept = turn_grid_keep({gen5}, from, gen5, G5);
                }
                check(reused == std::vector<int>({0, 0, 24576, 24576, 49152}),
                      "#241 r4: a growing message reuses the last kept grid state every turn (it alternated 0 / 24576 / 0 / 49152)");
                // #241 r4: the thinking budget's phase 2 (prompt + thinking + closing tag) continues phase 1's own state
                const std::vector<int> p1 = {1, 2, 3, 4}, out1 = {5, 6, 7};  // phase 1: prompt, then 3 tokens (7 not yet read)
                std::vector<int> held_seq = p1; held_seq.insert(held_seq.end(), out1.begin(), out1.end());
                const int held = 6;  // the model's position after phase 1
                const std::vector<int> p2 = {1, 2, 3, 4, 5, 6, 7, 90, 91};  // + the closing tag
                check(continuation_reuse(2, held, held_seq, p2) == 6, "#241 r4: phase 2 reads only from phase 1's last token (it read all of its prompt)");
                check(continuation_reuse(1, held, held_seq, p2) == 0 && continuation_reuse(0, held, held_seq, p2) == 0 &&
                          continuation_reuse(2, 0, held_seq, p2) == 0 &&
                          continuation_reuse(2, held, held_seq, std::vector<int>{1, 2, 3, 4, 5, 8, 7, 90}) == 0 &&
                          continuation_reuse(2, held, held_seq, std::vector<int>{1, 2, 3, 4, 5, 6}) == 0,
                      "no continuation: another phase, nothing held, the thinking re-encoded to other tokens, or a shorter prompt");
                check(turn_grid_keep({gen}, 0, gen, G) == 24576 && turn_grid_keep({gen}, 24576, gen, G) == 24576 &&
                          turn_grid_keep({gen}, 30000, gen, G) == 0 && turn_grid_keep({}, 0, 5000, G) == 0 && turn_grid_keep({1500, 3000}, 1500, 2524, 1024) == 0,
                      "the grid state kept: past the resume point, or the resume point when it is the last boundary; none at a message start");
            }
            check(turn_block_kept_at(s1, 0, gen, G, 2048) == 30720 && turn_block_kept_at(s1, 30720, gen, G, 2048) == 0,
                  "the third kept state: the message's last selection-block boundary, past the resume point");
            check(turn_block_kept_at({}, 0, 24577, G, 2048) == 0 && turn_block_kept_at({}, 0, 27000, G, 2048) == 26624,
                  "none on the grid's own boundary (turn_grid_kept_at keeps it), else the block inside the chunk");
            check(turn_block_kept_at({1500, 3000}, 0, 2300, 1024, 512) == 2012 && turn_block_kept_at({1500, 3000}, 0, 3000, 1024, 512) == 0 && turn_block_kept_at(s1, 0, gen, G, 3000) == 0,
                  "blocks count from the message's own start; a block that does not divide the grid keeps nothing");
            {   // resumed at the block state: the cold read's grid chunks from there (the first one short)
                const std::vector<int> s2 = {40049, 67594};
                const auto res = chunks(s2, 30720, 67601, G);
                check(res == std::vector<int>({32768, 40049, 48241, 56433, 64625, 67594, 67601}),
                      "resumed at 30720: 2048 rows to the grid, the cold read's chunks after it");
            }
            check(split_first_token_late(true, true) && !split_first_token_late(true, false) && !split_first_token_late(false, true)
                  && split_drain_refill(true, true, false) && !split_drain_refill(true, true, true) && !split_drain_refill(true, false, false),
                  "--split layer, a multi-chunk prompt: the first token after every rank's refill; the ranks before the last drain theirs");
            check(kSplitTurnGrid == 8192 && split_prefill_chunk(31741, 32768) == kSplitTurnGrid,
                  "--split layer: the turn grid is the chunk the split pipeline picks at 32K, a constant of the server");
        }
    }
    {   // image prompts: Qwen3-VL M-RoPE positions (llama.cpp mtmd): t / h / w over the image grid, text after at + max(nx, ny)
        int end = 0;
        const auto pos = image_rope_positions(10, {{2, 6, 3, 2, 0}}, &end);  // 2 text, a 3 x 2 image (6 placeholders), 2 text
        const std::vector<int> want = {0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 2, 2, 4, 2, 3, 2, 2, 3, 3, 2, 3, 4, 5, 5, 5, 6, 6, 6};
        check(pos == want && end == 7, "image: (t, h, w) = (p, p + r / nx, p + r % nx), the next token at p + max(nx, ny)");
        const auto tall = image_rope_positions(5, {{0, 4, 1, 4, 0}}, &end);
        check(tall[3 * 3 + 1] == 3 && tall[3 * 3 + 2] == 0 && tall[3 * 4] == 4 && end == 5, "a 1 x 4 image: rows advance h, the next token by ny");
        const auto text = image_rope_positions(4, {}, &end);
        check(end == 4 && text[9] == 3 && text[10] == 3 && text[11] == 3, "text only: t = h = w = the position");
        bool threw = false;
        try { image_rope_positions(5, {{3, 4, 2, 2, 0}}, &end); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "an image past the prompt's end is refused");
        threw = false;
        try { image_rope_positions(8, {{4, 1, 1, 1, 0}, {2, 1, 1, 1, 0}}, &end); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "images out of order are refused");
    }
    {   // the first chunk's early host prep cuts the chunk the loop reads (prompt_step_rows; Qwen4-35B-A3B, a 32K chat then a
        // 114K prompt sharing its first 16384 tokens: "prefill host prep was made for other tokens", HTTP 500)
        // P0: the grid state at 16384 of the first message (the files); tail: snap_rows_ left by the idle prefill of the
        // returned answer (its own short chunk, turn_min_chunk), which the restore of the grid state does not swap
        const int P = 114023, P0 = 16384, grid = 16384, chunk = 16384, tail = turn_min_chunk(700);
        const std::vector<int> s = {31000, 31950, 70000, 114000};  // message starts past kTurnMin
        const int T = P - P0;
        auto cut = [&](int b, int rows) { return turn_piece_end(s, b, P, std::min(grid, rows)); };  // chunk_end, turn prompt
        const int loop_rows = prompt_step_rows(true, false, tail, T, chunk);
        check(loop_rows == chunk, "turn prompt: chunks of the plan's chunk, the snapshot's tail rows do not apply");
        check(cut(P0, reused_read_rows(false, tail, T, chunk)) != cut(P0, loop_rows),
              "turn prompt: the old prep cut (reused_read_rows) differs from the loop's first chunk (the failure this guards)");
        check(cut(P0, prompt_step_rows(true, false, tail, T, chunk)) == cut(P0, loop_rows) && cut(P0, loop_rows) == 31000,
              "turn prompt: the prep's first chunk is the loop's (to the next message start)");
        for (const bool live : {false, true})
            for (const int t : {0, 8, 2048})
                for (const int n : {29, 300, 35924})
                    check(prompt_step_rows(false, live, t, n, 9216) == reused_read_rows(live, t, n, 9216),
                          "other prompts: reused_read_rows, as before");
    }
    {   // #271: a resumed turn whose start (24576) is not a multiple of the planned chunk (21504), while every chunk on
        // the server's turn grid (24576) already fits in 21504: keeping the grid reads [24576, 45176) as one chunk instead
        // of shifting to a 21504 grid and splitting at 43008 with a 2168-token tail.
        const int P0 = 24576, P = 45176, grid = 24576, ch = 21504;
        const std::vector<int> s;
        auto pieces = [&](int from, int end, int c) {
            std::vector<int> e; for (int b = from; b < end; b = e.back()) e.push_back(turn_piece_end(s, b, end, c)); return e; };
        const int eff = turn_piece_chunk(s, P0, P, grid, ch);
        check(eff == grid && pieces(P0, P, eff) == std::vector<int>({P}),
              "#271: resumed at 24576 with grid 24576 and chunk 21504 reads [24576, 45176) in one chunk");
        // with a message start inside the tail, both chunks still fit in 21504 and keep the grid without splitting at 43008
        const std::vector<int> s2 = {45170};
        check(turn_piece_chunk(s2, P0, P, grid, ch) == grid,
              "#271: message start inside the tail still keeps the grid when every chunk fits");
        // when a grid chunk genuinely exceeds ch, still cap at ch to respect VRAM budget
        check(turn_piece_chunk(s, 0, 40000, grid, 16384) == 16384,
              "#271: cap at ch when a grid chunk exceeds ch");
    }
    {   // --turn-chunks fast: plain chunks from the read's start, cut at the kept message start; short pieces in decode steps
        auto pieces = [](int from, int P, int ch, int kept) {
            std::vector<int> e; for (int b = from; b < P; b = e.back()) e.push_back(turn_fast_piece_end(from, b, P, ch, kept)); return e; };
        // 33K in 200 short messages, the generation prompt at 32990: two grid chunks and the rest, then 64-row steps
        check(pieces(0, 32999, 16384, 32990) == std::vector<int>({16384, 32768, 32990, 32999}),
              "200 messages: 16K chunks over the message starts, cut at the kept start, the generation prompt whole");
        check(pieces(32990, 33040, 16384, 33030) == std::vector<int>({33030, 33040}),
              "a short follow-up: 64-row fast steps, no plan");
        check(pieces(0, 1000, 256, 0) == std::vector<int>({256, 512, 768, 1000}), "no kept start: the plain grid");
        check(turn_fast_has_long(0, 32999, 32990) && !turn_fast_has_long(32990, 33040, 33030) && turn_fast_has_long(100, 500, 0) &&
              turn_fast_has_long(0, 400, 300) && !turn_fast_has_long(0, 400, 200), "a layer-major piece when a part has kTurnShort tokens or more");
    }
    {   // batched speculative verify supports both MTP and DFlash2 drafters
        check(batched_spec_step(4, 3, false, true), "drafter loaded: four sequences share one pass");
        check(!batched_spec_step(4, 3, false, false), "no drafter loaded: sequences with drafts step one at a time");
        check(!batched_spec_step(1, 3, false, true) && !batched_spec_step(4, 3, true, true) && !batched_spec_step(4, -1, false, true),
              "one sequence, images or no drafts: step alone");
        // 2.1.0 review: plain decode (no --mtp, so no MTP head) with several users had become serial
        check(batched_spec_step(4, 0, false, false), "plain decode without a drafter: four sequences still share one pass");
    }
    {   // fused conv+GDN arch gate: Blackwell sm_120/sm_121 only, never Volta/Ampere/Ada/Hopper
        check(!gdn_fused_arch_ok(7, 0) && !gdn_fused_arch_ok(8, 6) && !gdn_fused_arch_ok(8, 9) && !gdn_fused_arch_ok(9, 0),
              "gdn_fused_arch_ok: off below Blackwell sm_120");
        check(gdn_fused_arch_ok(12, 0) && gdn_fused_arch_ok(12, 1),
              "gdn_fused_arch_ok: enabled on sm_120 and sm_121");
    }
    {   const size_t MB = size_t(1) << 20;
        check(is_auto_kv_pick(sel_builtin_auto_kv(4000 * MB, 3590 * MB, 1900 * MB, 1300 * MB), "bf16"), "auto kv: bf16 when it fits");
        check(is_auto_kv_pick(sel_builtin_auto_kv(2000 * MB, 3590 * MB, 1900 * MB, 1300 * MB), "qsa-q8"), "auto kv: q8 when only it and q8q4 fit");
        check(is_auto_kv_pick(sel_builtin_auto_kv(1500 * MB, 3590 * MB, 1900 * MB, 1300 * MB), "qsa-q8q4"), "auto kv: q8q4 when only it fits");
        check(is_auto_kv_pick(sel_builtin_auto_kv(0, 3590 * MB, 3470 * MB, 3448 * MB, false, 131072, false, false, true), "bf16"),
              "auto kv: nothing fits beside the banks with --exact -> bf16 + host K/V, not q8q4");
    }
    {   check(resolve_fn_kv_name(nullptr) == "bf16" && resolve_fn_kv_name("") == "bf16" &&
              resolve_fn_kv_name("f16") == "bf16" && resolve_fn_kv_name("bf16") == "bf16" &&
              resolve_fn_kv_name("bf16/bf16") == "bf16" && resolve_fn_kv_name("f16/bf16") == "bf16" &&
              resolve_fn_kv_name("q8") == "qsa-q8" && resolve_fn_kv_name("q8/q8") == "qsa-q8" &&
              resolve_fn_kv_name("q8_0") == "qsa-q8" && resolve_fn_kv_name("q8_0/q8_0") == "qsa-q8" &&
              resolve_fn_kv_name("qsa-q8") == "qsa-q8" && resolve_fn_kv_name("q8/q4") == "qsa-q8q4" &&
              resolve_fn_kv_name("q8_0/q4_0") == "qsa-q8q4" && resolve_fn_kv_name("q8/q4_0") == "qsa-q8q4" &&
              resolve_fn_kv_name("q8_0/q4") == "qsa-q8q4" && resolve_fn_kv_name("tq3") == "tq3" &&
              resolve_fn_kv_name("a/b/c") == "a/b/c" && resolve_fn_kv_name("bogus") == "bogus",
              "resolve_fn_kv_name maps Q8/Q4/BF16 aliases cleanly and preserves unknown/explicit names");
    }
    {   // Section 1: expert-path selection table per (format, cc, rows, dedup) across FullSlots, CacheSplit, Fallback, Waves
        const int ccs[] = {70, 86, 89, 120, 121};
        const int row_cases[] = {1, 4, 65};
        for (int cc : ccs) {
            const bool mma = cc >= 80;
            for (int rows : row_cases) {
                for (bool dedup : {false, true}) {
                    // IQ4_N: Volta fuses Matvec2Swiglu (rows=1) and Dedup2Swiglu (dedup && rows>1) in both FullSlots & CacheSplit;
                    // sm_80+ fuses Dedup2Swiglu only on FullSlots when dedup && rows>1; grouped GEMM on Fallback at 65+
                    const auto iq4n = expert_fmt_caps(ExpertFormatKind::Iq4n, cc);
                    const auto p_full = select_expert_path({ExpertDispatchMode::FullSlots, iq4n, iq4n, iq4n, true, rows, 2048, 768, dedup, false});
                    const bool want_d2sw = dedup && rows > 1;
                    const bool want_m2sw = !mma && rows == 1;
                    const bool want_d = dedup && rows > 1;
                    const GateUpKernel want_gu = want_d2sw ? GateUpKernel::Dedup2Swiglu : want_m2sw ? GateUpKernel::Matvec2Swiglu :
                                                 want_d ? GateUpKernel::Dedup2 : GateUpKernel::Matvec2;
                    const SwigluKernel want_sw = (want_d2sw || want_m2sw) ? SwigluKernel::Fused : SwigluKernel::Plain;
                    check(p_full.gate == want_gu, "Iq4n FullSlots gate/up path");
                    check(p_full.swiglu == want_sw, "Iq4n FullSlots swiglu");
                    check(p_full.down == (want_d ? DownKernel::Dedup : DownKernel::Matvec), "Iq4n FullSlots down");

                    const auto p_split = select_expert_path({ExpertDispatchMode::CacheSplit, iq4n, iq4n, iq4n, true, rows, 2048, 768, dedup, false});
                    if (mma) {
                        check(p_split.gate == (want_d ? GateUpKernel::Dedup2 : GateUpKernel::Matvec2) && p_split.swiglu == SwigluKernel::Plain,
                              "Iq4n sm_80+ CacheSplit never fuses SwiGLU");
                    } else {
                        check(p_split.gate == want_gu && p_split.swiglu == want_sw,
                              "Iq4n Volta CacheSplit matches FullSlots fused SwiGLU");
                    }

                    const auto p_fb = select_expert_path({ExpertDispatchMode::Fallback, iq4n, iq4n, iq4n, true, rows, 2048, 768, dedup, false});
                    check(p_fb.gate == (rows >= 65 ? GateUpKernel::Gemm : want_d ? GateUpKernel::Dedup2 : GateUpKernel::Matvec) &&
                          p_fb.down == (rows >= 65 ? DownKernel::Gemm : want_d ? DownKernel::Dedup : DownKernel::Matvec),
                          "Iq4n Fallback grouped GEMM from 65 rows");

                    // FNT (unmixed): Volta uses Matvec2Swiglu at rows=1; sm_80+ uses pre-rotated Matvec2Rot / DedupRot
                    const auto fnt = expert_fmt_caps(ExpertFormatKind::Fnt, cc);
                    const auto f_full = select_expert_path({ExpertDispatchMode::FullSlots, fnt, fnt, fnt, true, rows, 2048, 768, dedup, false});
                    if (!mma && (!dedup || rows == 1)) {
                        const GateUpKernel want_gu = (!dedup && rows == 1) ? GateUpKernel::Matvec2Swiglu : rows == 1 ? GateUpKernel::Matvec2Swiglu : GateUpKernel::Matvec2;
                        check(f_full.gate == want_gu && f_full.swiglu == (rows == 1 ? SwigluKernel::Fused : SwigluKernel::Plain) && f_full.down == DownKernel::Matvec,
                              "Fnt Volta rows=1 uses Matvec2Swiglu without down rot128");
                    } else if (!mma && dedup && rows > 1) {
                        check(f_full.gate == GateUpKernel::Dedup2 && f_full.swiglu == SwigluKernel::Plain && f_full.down == DownKernel::Dedup,
                              "Fnt Volta dedup rows>1 keeps plain SwiGLU and Dedup");
                    } else if (mma) {
                        check(f_full.gate == (want_d ? GateUpKernel::Dedup2Rot : GateUpKernel::Matvec2Rot) &&
                              f_full.swiglu == SwigluKernel::Rot128 &&
                              f_full.down == (want_d ? DownKernel::DedupRot : DownKernel::MatvecRot),
                              "Fnt sm_80+ uses Rot128 + Dedup2Rot/DedupRot/MatvecRot");
                    }
                    const auto f_split = select_expert_path({ExpertDispatchMode::CacheSplit, fnt, fnt, fnt, true, rows, 2048, 768, dedup, false});
                    if (!mma && rows == 1) {
                        check(f_split.gate == GateUpKernel::Matvec2Swiglu && f_split.swiglu == SwigluKernel::Fused,
                              "Fnt Volta CacheSplit rows=1 uses Matvec2Swiglu");
                    } else if (mma) {
                        check(f_split.gate == (want_d ? GateUpKernel::Dedup2Rot : GateUpKernel::Matvec2Rot) &&
                              f_split.swiglu == SwigluKernel::Rot128,
                              "Fnt sm_80+ CacheSplit uses Dedup2Rot/Matvec2Rot + Rot128");
                    }
                }
            }
            // Mixed gate/up formats (e.g. Unsloth UD K4 gate + K6 up + Iq4n down) and non-128-aligned dims
            const auto k4 = expert_fmt_caps(ExpertFormatKind::K4, cc);
            const auto k6 = expert_fmt_caps(ExpertFormatKind::K6, cc);
            const auto k3 = expert_fmt_caps(ExpertFormatKind::K3, cc);
            const auto mix = select_expert_path({ExpertDispatchMode::FullSlots, k4, k6, k3, false, 4, 2048, 768, true, false});
            check(mix.gate == GateUpKernel::Dedup && mix.up == GateUpKernel::Dedup && mix.down == DownKernel::Dedup,
                  "mixed gate/up formats run separate Dedup launches");
            const auto k3_1 = select_expert_path({ExpertDispatchMode::FullSlots, k3, k3, k3, true, 1, 2048, 768, true, false});
            check(k3_1.gate == GateUpKernel::Matvec && k3_1.down == DownKernel::Matvec, "K3 has no matvec2 at rows=1");

            // FullSlots device dedup maps cap at 1024 assignments (moe_dedup_maps): A > 1024 must decline dedup
            check(full_slots_dedup_allowed(false, false, 128, 8) &&
                  full_slots_dedup_allowed(false, false, 102, 10) &&
                  !full_slots_dedup_allowed(false, false, 129, 8) &&
                  !full_slots_dedup_allowed(false, false, 103, 10) &&
                  !full_slots_dedup_allowed(false, false, 128, 10) &&
                  !full_slots_dedup_allowed(false, false, 1025, 1) &&
                  !full_slots_dedup_allowed(false, false, 0, 8) &&
                  !full_slots_dedup_allowed(false, false, 4, 0) &&
                  !full_slots_dedup_allowed(true, false, 4, 8) &&
                  !full_slots_dedup_allowed(false, true, 4, 8),
                  "full_slots_dedup_allowed enforces A <= 1024 and excludes grouped GEMM");
            const auto k4_1024 = select_expert_path({ExpertDispatchMode::FullSlots, k4, k4, k4, true, 128, 2048, 768,
                                                     full_slots_dedup_allowed(false, false, 128, 8), false});
            const auto k4_wide = select_expert_path({ExpertDispatchMode::FullSlots, k4, k4, k4, true, 128, 2048, 768,
                                                     full_slots_dedup_allowed(false, false, 128, 10), false});
            check(k4_1024.dedup_gu && k4_1024.dedup_dn &&
                  !k4_wide.dedup_gu && !k4_wide.dedup_dn &&
                  k4_wide.gate == GateUpKernel::Matvec2 && k4_wide.down == DownKernel::Matvec,
                  "FullSlots K4 keeps dedup at A=1024 and falls back to Matvec2/Matvec at A>1024");
            const auto tqt = expert_fmt_caps(ExpertFormatKind::Tqt, cc);
            const auto tqt_wide = select_expert_path({ExpertDispatchMode::FullSlots, tqt, tqt, tqt, true, 128, 2048, 768,
                                                      full_slots_dedup_allowed(false, false, 128, 10), false});
            check(!tqt_wide.dedup_gu && !tqt_wide.dedup_dn &&
                  tqt_wide.gate == (mma ? GateUpKernel::Matvec2Rot : GateUpKernel::Matvec2) &&
                  tqt_wide.down == (mma ? DownKernel::MatvecRot : DownKernel::Matvec),
                  "FullSlots TQT declines dedup at A>1024");

            // GSQ_Q2_0 grouped GEMM at cols%64==0 vs X3 dedup (sm_80+ only; A <= 1024 boundary via full_slots_dedup_allowed)
            const auto gsq = expert_fmt_caps(ExpertFormatKind::GsqQ2, cc);
            const auto x3 = expert_fmt_caps(ExpertFormatKind::X3, cc);
            check(x3.has_matvec == mma && x3.has_dedup == mma, "X3 expert capabilities gated on sm_80+ MMA");
            check(full_slots_dedup_allowed(false, false, 128, 8) &&
                  !full_slots_dedup_allowed(false, false, 128, 10) &&
                  !full_slots_dedup_allowed(false, false, 1025, 1) &&
                  !full_slots_dedup_allowed(true, false, 4, 8) &&
                  !full_slots_dedup_allowed(false, true, 4, 8),
                  "full_slots_dedup_allowed enforces A <= 1024 and excludes grouped GEMM");
            const auto gsq_65 = select_expert_path({ExpertDispatchMode::Fallback, gsq, gsq, gsq, true, 65, 1920, 768, true, false});
            const auto x3_1 = select_expert_path({ExpertDispatchMode::FullSlots, x3, x3, x3, true, 1, 2048, 768,
                                                  full_slots_dedup_allowed(false, false, 1, 8), false});
            const auto x3_6 = select_expert_path({ExpertDispatchMode::FullSlots, x3, x3, x3, true, 6, 2048, 768,
                                                  full_slots_dedup_allowed(false, false, 6, 8), false});
            const auto x3_1024 = select_expert_path({ExpertDispatchMode::FullSlots, x3, x3, x3, true, 128, 2048, 768,
                                                     full_slots_dedup_allowed(false, false, 128, 8), false});
            const auto x3_65 = select_expert_path({ExpertDispatchMode::Fallback, x3, x3, x3, true, 65, 2048, 768, true, false});
            const auto x3_wide = select_expert_path({ExpertDispatchMode::FullSlots, x3, x3, x3, true, 128, 2048, 768,
                                                     full_slots_dedup_allowed(false, false, 128, 10), false});
            check(gsq_65.gate == GateUpKernel::Gemm && gsq_65.down == DownKernel::Gemm &&
                  x3_1.gate == GateUpKernel::Matvec && x3_1.down == DownKernel::Matvec &&
                  x3_wide.gate == GateUpKernel::Matvec && x3_wide.down == DownKernel::Matvec &&
                  !x3_wide.dedup_gu && !x3_wide.dedup_dn,
                  "GSQ_Q2 uses grouped GEMM at 65+; X3 falls back to Matvec at rows=1 or A>1024");
            if (mma) {
                check(x3_6.gate == GateUpKernel::Dedup2 && x3_6.down == DownKernel::Dedup && x3_6.dedup_gu && x3_6.dedup_dn &&
                      x3_1024.gate == GateUpKernel::Dedup2 && x3_1024.down == DownKernel::Dedup &&
                      x3_65.gate == GateUpKernel::Dedup2 && x3_65.down == DownKernel::Dedup,
                      "X3 sm_80+ uses Dedup2/Dedup for rows>1 up to A=1024");
            } else {
                check(!x3_6.dedup_gu && !x3_6.dedup_dn &&
                      x3_65.gate == GateUpKernel::Sliced && x3_65.down == DownKernel::Sliced,
                      "X3 Volta declines dedup and matvec");
            }
            const auto w_dedup = select_expert_path({ExpertDispatchMode::Waves, k4, k4, k4, true, 128, 2048, 768, true, false});
            const auto w_gemm = select_expert_path({ExpertDispatchMode::Waves, k4, k4, k4, true, 512, 2048, 768, true, true});
            const auto w_iq4l_gemm = select_expert_path({ExpertDispatchMode::Waves, expert_fmt_caps(ExpertFormatKind::Iq4l, cc),
                                                        expert_fmt_caps(ExpertFormatKind::Iq4l, cc), expert_fmt_caps(ExpertFormatKind::Iq4l, cc),
                                                        true, 512, 1152, 640, true, true});
            const auto w_q8e_gemm = select_expert_path({ExpertDispatchMode::Waves, expert_fmt_caps(ExpertFormatKind::Q8e, cc),
                                                       expert_fmt_caps(ExpertFormatKind::Q8e, cc), expert_fmt_caps(ExpertFormatKind::Q8e, cc),
                                                       true, 512, 1152, 640, true, true});
            check(w_dedup.gate == GateUpKernel::Dedup2 && w_dedup.down == DownKernel::Dedup &&
                  w_gemm.gate == GateUpKernel::Gemm && w_gemm.down == DownKernel::Gemm &&
                  w_iq4l_gemm.gate == GateUpKernel::Gemm && w_q8e_gemm.gate == GateUpKernel::Gemm,
                  "Waves picks Dedup2/Dedup vs Gemm (with 128 align on Iq4l/Q8e)");
        }
    }
    {   // Section 1: per-arch defaults table (sm_70 / 86 / 89 / 120 / 121)
        const ArchDefaults v100 = arch_defaults(70, true, false);
        check(!v100.mma_m16n8 && !v100.tile_experts && v100.layer_graphs && v100.drafts == 3 &&
              v100.kv_host_keep == kKvHostKeepSmallCard && v100.cpu_pool_auto && v100.cpu_pool_rows == kCpuPoolRows &&
              v100.gdn_vpw == 2 && v100.gdn_vpw_multi == 2 && v100.gdn_vpw_tree == 2,
              "sm_70 Volta: plain rows, layer graphs on, vpw 2, small-card drafts/kv_host_keep");

        const ArchDefaults rtx3090 = arch_defaults(86, false, false);
        check(rtx3090.mma_m16n8 && rtx3090.tile_experts && rtx3090.layer_graphs && rtx3090.drafts == 5 &&
              rtx3090.kv_host_keep == kKvHostKeepDefault && !rtx3090.cpu_pool_auto &&
              rtx3090.gdn_vpw == 2 && rtx3090.gdn_vpw_multi == 8 && rtx3090.gdn_vpw_tree == 4,
              "sm_86 RTX 3090: tiled banks, layer graphs on, vpw 2/8");

        const ArchDefaults ada4090 = arch_defaults(89, false, false);
        check(ada4090.mma_m16n8 && ada4090.tile_experts && ada4090.layer_graphs && ada4090.drafts == 5 &&
              ada4090.kv_host_keep == kKvHostKeepDefault &&
              ada4090.gdn_vpw == 4 && ada4090.gdn_vpw_multi == 8 && ada4090.gdn_vpw_tree == 4,
              "sm_89 Ada: tiled banks, layer graphs on, vpw 4/8");

        const ArchDefaults bw5060ti = arch_defaults(120, true, false);
        check(bw5060ti.mma_m16n8 && bw5060ti.tile_experts && !bw5060ti.layer_graphs && bw5060ti.drafts == 3 &&
              bw5060ti.kv_host_keep == kKvHostKeepSmallCard && bw5060ti.cpu_pool_auto &&
              bw5060ti.gdn_vpw == 4 && bw5060ti.gdn_vpw_multi == 8 && bw5060ti.gdn_vpw_tree == 4,
              "sm_120 Blackwell discrete (5060 Ti): layer graphs off, small-card drafts 3 and kv_host_keep 16384");

        const ArchDefaults gb10_s = arch_defaults(121, false, true, 1);
        const ArchDefaults gb10_l = arch_defaults(121, false, true, 8);
        check(gb10_s.mma_m16n8 && gb10_s.tile_experts && gb10_s.layer_graphs && gb10_s.drafts == 7 &&
              gb10_s.kv_host_keep == kKvHostKeepDefault && !gb10_s.cpu_pool_auto &&
              gb10_s.gdn_vpw == 2 && gb10_s.gdn_vpw_multi == 2 && gb10_l.gdn_vpw == 4 && gb10_l.gdn_vpw_multi == 4 &&
              gb10_s.gdn_vpw_tree == 4,
              "sm_121 GB10 unified: layer graphs on, drafts 7, gdn_vpw 2 for <=4 tokens and 4 above");
    }
    {   // Section 6: draft window from live miss rate + drafter by residency
        check(live_draft_window(7, 200.0, true) == 7 && live_draft_window(5, 200.0, true) == 5,
              "resident experts never trim the draft window regardless of counter input");
        check(live_draft_window(0, 100.0, false) == 0 && live_draft_window(1, 200.0, false) == 1 &&
              live_draft_window(5, 0.0, false) == 5 && live_draft_window(5, kLiveDraftMissLow, false) == 5,
              "zero drafts, single draft, or low miss rate keep base_drafts");
        const int mid_7 = live_draft_window(7, (kLiveDraftMissLow + kLiveDraftMissHigh) * 0.5, false);
        const int mid_5 = live_draft_window(5, (kLiveDraftMissLow + kLiveDraftMissHigh) * 0.5, false);
        check(mid_7 > 2 && mid_7 < 7 && mid_5 > 2 && mid_5 <= 4,
              "moderate spill trims monotonically toward the floor");
        check(live_draft_window(7, kLiveDraftMissHigh, false) == 2 &&
              live_draft_window(7, 300.0, false) == 2 &&
              live_draft_window(5, 200.0, false, 3) == 3,
              "heavy spill clamps at min_drafts");

        LiveDraftWindow w{};
        check(w.window(5, false) == 5, "warmup before observations keeps base_drafts");
        w.observe(200);
        check(w.window(5, false) == 5, "single step keeps base_drafts until EMA warms");
        for (int i = 0; i < 16; ++i) w.observe(180);
        check(w.window(5, false) == 2 && w.window(5, true) == 5,
              "sustained high misses trim non-resident window to floor while resident stays full");
        for (int i = 0; i < 24; ++i) w.observe(0);
        check(w.window(5, false) == 5, "window recovers back to base_drafts once misses drop");

        check(select_drafter_by_residency(true, true, true) == DrafterChoice::Dflash2,
              "both available and all experts resident: DFlash2");
        check(select_drafter_by_residency(true, true, false) == DrafterChoice::Mtp,
              "both available and experts spill: MTP keeps VRAM for banks");
        check(select_drafter_by_residency(true, false, false) == DrafterChoice::Dflash2,
              "DFlash2-only without MTP stays DFlash2 even on spill");
        check(select_drafter_by_residency(false, true, true) == DrafterChoice::Mtp &&
              select_drafter_by_residency(false, false, true) == DrafterChoice::None,
              "MTP-only and no-drafter edge cases");

        check(should_load_dflash(4, true, false, false, true, false),
              "multi-slot auto-slots DFlash2-only discrete card loads DFlash2 for solo fast path and post-bank gating");
        check(!should_load_dflash(4, true, false, false, false, false),
              "multi-slot fixed-slot non-resident discrete card keeps DFlash2 disabled");
        check(!should_load_dflash(4, true, true, false, true, false),
              "multi-slot dual-drafter spilling discrete card keeps MTP instead of DFlash2");
        check(should_load_dflash(1, true, false, false, true, false),
              "single-slot non-resident discrete card keeps DFlash2");
        check(should_load_dflash(16, true, false, false, true, true),
              "multi-slot unified memory (GB10 pre-warmup) loads batched DFlash2");
        check(!should_load_dflash(16, true, true, false, true, true),
              "multi-slot dual drafter with spilling experts falls back to MTP");
        check(should_load_dflash(16, true, true, true, true, false),
              "multi-slot discrete card loads batched DFlash2 when all experts fit");
        check(!should_load_dflash(1, true, true, false, true, false, true),
              "small V100 with an MTP head: DFlash2 stays unloaded, MTP drafts");
        check(should_load_dflash(1, true, false, false, true, false, true),
              "small V100 without an MTP head: DFlash2 is still the only drafter");
        check(should_load_dflash(1, true, true, false, true, false, false),
              "3090-class single slot, auto slots: DFlash2 loads as before");
    }
    {   // MTP step graphs (fn_mtp.cpp mtp_batch_graph)
        check(mtp_graph_ok(1, 8, false, true, false, false, true, true, 40, 1024, false) &&
              mtp_graph_ok(5, 8, false, true, false, false, true, true, 40, 1024, false), "draft and catch-up rows take the MTP graph");
        check(!mtp_graph_ok(3, 8, true, true, false, false, true, true, 40, 1024, false), "prompt rows (image embeddings) stay eager");
        check(!mtp_graph_ok(9, 8, false, true, false, false, true, true, 40, 1024, false) &&
              !mtp_graph_ok(0, 8, false, true, false, false, true, true, 40, 1024, false), "row count outside 1..max stays eager");
        check(!mtp_graph_ok(1, 8, false, false, false, false, true, true, 40, 1024, false), "no decode arena: eager");
        check(!mtp_graph_ok(1, 8, false, true, true, false, true, true, 40, 1024, false) &&
              !mtp_graph_ok(1, 8, false, true, false, true, true, true, 40, 1024, false), "hot/cold or --split: eager");
        check(!mtp_graph_ok(1, 8, false, true, false, false, false, true, 40, 1024, false), "no device embedding table: eager");
        check(!mtp_graph_ok(1, 8, false, true, false, false, true, false, 40, 1024, false), "host K/V: eager");
        check(!mtp_graph_ok(1, 8, false, true, false, false, true, true, 0, 1024, false) &&
              !mtp_graph_ok(2, 8, false, true, false, false, true, true, 1023, 1024, false) &&
              mtp_graph_ok(1, 8, false, true, false, false, true, true, 1023, 1024, false), "needs a prompt and room for the rows");
        check(!mtp_graph_ok(1, 8, false, true, false, false, true, true, 40, 1024, true), "a failed capture stays eager");
        check(capture_cacheable(3, 3) && !capture_cacheable(3, 4), "an exec with a capture-time cudaMalloc is not kept");
        int a0 = 0, a1 = 0;
        check(keep_request_graphs(7, 7, 2, 2, &a0, &a0, false), "a kept model with unmoved buffers keeps its graphs");
        check(!keep_request_graphs(7, 8, 2, 2, &a0, &a0, false), "a moved buffer re-captures");
        check(!keep_request_graphs(7, 7, 2, 3, &a0, &a0, false), "new expert banks re-capture");
        check(!keep_request_graphs(7, 7, 2, 2, &a0, &a1, false), "a new decode arena re-captures");
        check(!keep_request_graphs(7, 7, 2, 2, &a0, &a0, true), "an image prompt's M-RoPE table re-captures");
        check(keep_mtp_graphs(true, 2, 2, &a0, &a0), "kept MTP graphs reuse their kv_epoch on the same banks and arena");
        check(!keep_mtp_graphs(false, 2, 2, &a0, &a0), "empty MTP graph cache has nothing to keep");
        check(!keep_mtp_graphs(true, 1, 2, &a0, &a0), "MTP graphs from older expert banks do not advance kv_epoch");
        check(!keep_mtp_graphs(true, 2, 2, &a0, &a1), "MTP graphs from another decode arena do not advance kv_epoch");
        check(rebuild_mtp_bank(true, false, 256, 256, 900, 800), "a partial MTP bank of a full-plan cache is rebuilt after a prompt");
        check(!rebuild_mtp_bank(true, true, 256, 256, 900, 800) && !rebuild_mtp_bank(false, false, 256, 256, 900, 800),
              "a full or missing MTP bank is left (a missing one is built by its first use)");
        check(!rebuild_mtp_bank(true, false, 128, 256, 900, 800), "a cache planned for fewer experts keeps its bank");
        check(!rebuild_mtp_bank(true, false, 256, 256, 700, 800), "no room after the refill: the partial bank stays");
        check(decode_pos_bucket(45, 262144, false) == 1024 && decode_pos_bucket(513, 262144, false) == 1024 &&
              decode_pos_bucket(1500, 262144, false) == 4096 &&
              decode_pos_bucket(5000, 262144, true) == 32768 &&
              decode_pos_bucket(70000, 262144, true) == 262144,
              "position buckets: 4 coarse buckets across 0..262144");
        check(decode_pos_bucket_multi(45, 262144, false) == 512 && decode_pos_bucket_multi(513, 262144, false) == 1024 &&
              decode_pos_bucket_multi(5000, 262144, true) == 32768,
              "multi position buckets: 512 bucket before 1024");
        check(full_step_graph_min_free_bytes() == bank_tier_keep_bytes(false, true) / 2,
              "full_step_graph_min_free_bytes derives from bank_tier_keep_bytes");
        check(decode_pos_bucket(5000, 8192, true) == 8192 && decode_pos_bucket(300, 256, false) == 256,
              "position buckets: capped by the capacity");
        {
            std::set<int> dense_b, all_b;
            int prev_dense = 0, prev_sparse = 0;
            for (int r : {1, 45, 512, 513, 1024, 1025, 2048, 2049, 4096, 4097, 8192, 16384, 32768, 32769, 65536, 131072, 262144}) {
                const bool sp = r > 2048;
                const int b = decode_pos_bucket(r, 262144, sp);
                check(b >= r && b <= 262144, "position bucket monotonic bound at rows_end=" + std::to_string(r));
                if (!sp) { check(b >= prev_dense, "dense bucket monotonic"); prev_dense = b; dense_b.insert(b); }
                else { check(b >= prev_sparse, "sparse bucket monotonic"); prev_sparse = b; }
                all_b.insert(b);
            }
            check(all_b.size() <= 4, "at most 4 distinct position buckets across 1..262144 (got " + std::to_string(all_b.size()) + ")");
        }
        check(decode_graph_cache_cap(size_t(24) << 30, size_t(4) << 30) == 16,
              "24 GB card caps static graph exec cache to 16");
        check(decode_graph_cache_cap(size_t(24) << 30, size_t(1) << 30) == 12,
              "tight free VRAM (< 1.5 GiB) drops static graph exec cache cap to 12 (enough for 2 parities x 6 widths)");
        check(decode_graph_cache_cap(size_t(32) << 30, 0) == 12, "nothing left under --vram-budget: the cache stays bounded");
        check(decode_graph_cache_cap(size_t(96) << 30, size_t(32) << 30) == 0,
              "high-VRAM card keeps graph cache unbounded");
        check(default_kv_host_keep(false, nullptr, 1088) == 65536 && default_kv_host_keep(false, nullptr, 0) == 32768 &&
              default_kv_host_keep(true, nullptr, 1088) == 16384,
              "qsa-q8 on >=16 GiB keeps 65536 (128K wholly on device before host-KV spill)");
    }
    {   // S3-decode: prompt-tail predicted-expert selective refill + miss-gated single-card drip
        const std::vector<int> total{100, 10, 50, 2, 0, 80};
        const std::vector<int> tail{0, 5, 0, 12, 0, 1};
        const auto ranked = bank_experts_tail(tail, total, 0, 4, false);
        check(ranked == std::vector<int>({3, 1, 5, 0}),
              "bank_experts_tail prioritizes prompt-tail active experts (3,1,5) over stale total-count peaks (0)");

        const auto p_sc = select_refill_policy(false, false, false, true);
        const auto hi_tail = plan_refill(96, 30, p_sc);
        check(hi_tail.now == 24 && hi_tail.later == 72,
              "partial-resident sm_80+ GPU caps synchronous tail preload at 24 and queues all remaining 72 for per-slot drip");
        const auto mid_tail = plan_refill(96, 20, p_sc);
        check(mid_tail.now == 20 && mid_tail.later == 76,
              "partial-resident sm_80+ GPU loads exact tail_count when in [16, 24] and queues all remaining held experts");
        const auto low_tail = plan_refill(96, 8, p_sc);
        check(low_tail.now == 16 && low_tail.later == 80,
              "partial-resident sm_80+ GPU floors synchronous tail preload at 16 when held >= 16");
        const auto p_v70 = select_refill_policy(false, false, false, false, 183, true);
        check(plan_refill(183, 30, p_v70).now == 183 && plan_refill(183, 6, p_v70).now == 183,
              "partial-resident sm_70 Volta GPU reloads full held set eagerly so short probes do not decode on half-empty banks");
        const auto tiny_held = plan_refill(5, 10, p_sc);
        check(tiny_held.now == 5 && tiny_held.later == 0,
              "plan_refill clamps to held when held < eager_min");
        const auto split_mode = plan_refill(96, 20, select_refill_policy(true, false, false, true));
        check(split_mode.now == 1 && split_mode.later == 95,
              "split layer keeps 1 + full drip behavior");
        const auto full_res = plan_refill(96, 20, select_refill_policy(false, false, true, true));
        check(full_res.now == 96 && full_res.later == 0,
              "full-resident single GPU reloads full held set immediately");

        // #295, #567: one keep for sizing the banks and for refilling them, whatever the number of sequences
        const size_t MB = size_t(1) << 20;
        check(lent_refill_keep_bytes(false, 1, 128, 256, false) == 256 * MB &&
              lent_refill_keep_bytes(false, 4, 128, 256, false) == 256 * MB &&
              lent_refill_keep_bytes(true, 1, 256, 256, false) == 256 * MB &&
              lent_refill_keep_bytes(true, 1, 128, 256, false) == 512 * MB &&
              lent_refill_keep_bytes(true, 1, 256, 256, true) == 512 * MB &&
              lent_refill_keep_bytes(true, 2, 128, 256, false) == 512 * MB && lent_refill_keep_bytes(true, 2, 256, 256, false) == 512 * MB,
              "lent_refill_keep_bytes is bank_tier_keep_bytes: 512 MB on a small card but for one sequence with every expert resident");
    }
    {   // Volta sm_70 small-card defaults: next-layer guess prefetch off, tau 0.80 for <=256 experts
        check(!next_layer_prefetch(70, true) && next_layer_prefetch(70, false) && next_layer_prefetch(86, true) && next_layer_prefetch(120, true),
              "next_layer_prefetch disabled only on Volta sm_70 small cards");
        check(!arch_defaults(70, true, false).next_layer_prefetch && arch_defaults(86, true, false).next_layer_prefetch,
              "arch_defaults propagates next_layer_prefetch");
        check(mtp_draft_tau(70, 256) == 0.80f && mtp_draft_tau(86, 256) == 0.88f && mtp_draft_tau(70, 512) == kDraftTau &&
              mtp_draft_tau(121, 256, true) == kDraftTau && mtp_draft_tau(120, 256, false) == 0.88f,
              "mtp_draft_tau uses 0.80 for 35B MoE on Volta sm_70, kDraftTau on sm_121 unified, and 0.88 elsewhere");
    }
    {   // Volta-only kernel and slot choices stay off sm_80+
        using tqllm::flashnext::I8hKernel;
        check(i8h_kernel(true, true, 4, 2048) == I8hKernel::Mma && i8h_kernel(false, true, 4, 2048) == I8hKernel::Fast && i8h_kernel(false, true, 2, 512) == I8hKernel::Fast, "sm_80+: I8H never takes the Volta kernel");
        bool exact_fast = true, same_1_to_16 = true, prefill_mma = true;
        for (int n = 1; n <= 16; ++n)
            same_1_to_16 &= !i8h_use_mma(false, true, false, n) && !i8h_use_mma(false, true, false, n, 32) && !i8h_use_mma(false, true, false, n, 8);
        for (int n = 17; n <= 32; ++n) {
            exact_fast &= !i8h_use_mma(true, true, false, n, 32);
            prefill_mma &= i8h_use_mma(false, true, false, n) && i8h_use_mma(false, true, false, n, 32);
        }
        check(exact_fast && i8h_use_mma(true, true, true, 3) && i8h_use_mma(true, true, true, 4), "i8h_use_mma: exact keeps Fast across 17..32 on !big_shape and MMA on big_shape");
        check(same_1_to_16, "i8h_use_mma: non-exact 1..16 keeps Fast on !big_shape");
        check(prefill_mma && !i8h_use_mma(false, true, false, 17, 8) && !i8h_use_mma(false, true, false, 33, 32), "i8h_use_mma: non-exact 17..32 uses MMA (default max_fast_tok=32)");
        check(i8h_kernel(false, false, 2, 512) == I8hKernel::Volta && i8h_kernel(false, false, 1, 512) == I8hKernel::Volta && i8h_kernel(false, false, 4, 48) == I8hKernel::Fast, "sm_70: Volta I8H kernel for 1+ tokens and cols % 32");
        check(small_card_mtp_slots(true, 256, 23) == 64 && small_card_mtp_slots(true, 256, 8) == 64, "sm_80+ small card keeps 64 MTP slots");
        check(small_card_mtp_slots(false, 256, 23) == 256 && small_card_mtp_slots(false, 256, 8) == 144 && small_card_mtp_slots(false, 256, 30) == 144 && small_card_mtp_slots(false, 512, 23) == 64, "sm_70 small card: all experts for quantised trunks, 144 for 8/16-bit, 64 above 256 experts");
    }
    {   // CopyIndex must match linear copy_draft across short/long sequences, extensions, history, and resets
        std::vector<int> hist0(400), hist1(600);
        for (size_t i = 0; i < hist0.size(); ++i) hist0[i] = int((i * 17 + 3) % 50);
        for (size_t i = 0; i < hist1.size(); ++i) hist1[i] = int((i * 31 + 7) % 70);
        std::vector<CopyHistoryEntry> h_idx(2);
        h_idx[0].toks = hist0;
        h_idx[1].toks = hist1;
        std::vector<const std::vector<int> *> h_lin = {&h_idx[1].toks, &h_idx[0].toks};

        std::vector<int> ctx;
        CopyIndex ctx_idx;
        for (int step = 0; step < 520; ++step) {
            ctx.push_back((step % 97) * 3 + (step / 200));
            if (step >= 300) {
                const int max_len = (step % 7) + 1;
                check(copy_draft_indexed(ctx, ctx_idx, h_idx, max_len) == copy_draft(ctx, h_lin, 3, max_len),
                      "CopyIndex incremental match");
                std::vector<int> ext = {ctx[size_t(step - 120)], ctx[size_t(step - 119)], 999999};
                std::vector<int> tmp = ctx;
                tmp.insert(tmp.end(), ext.begin(), ext.end());
                check(copy_draft_extended_indexed(ctx, ctx_idx, ext, h_idx, max_len) == copy_draft(tmp, h_lin, 3, max_len),
                      "CopyIndex extended match");
            }
        }
        ctx.assign(500, 42);
        ctx[498] = 43; ctx[499] = 44;  // forces 64-step collision chain fallback on repeated 42s when searching miss
        check(copy_draft_indexed(ctx, ctx_idx, h_idx, 7) == copy_draft(ctx, h_lin, 3, 7),
              "CopyIndex reset and collision fallback match");
    }
    {   // Dense pool sizing and one-pass threshold dispatchers for the unified prefill plan
        const size_t M = size_t(1) << 20;
        check(dense_pool_size(600 * M, 0) == 600 * M && dense_pool_size(600 * M, 88 * M) < 160 * M && dense_pool_size(100 * M, 88 * M) == 100 * M,
              "sized dense pool: the cap until a layer was seen, then the largest layer + margin, never above the cap");
        check(prefill_one_pass_max(2048, false, 614 * M) == 2560 && prefill_one_pass_max(2048, true, 1200 * M) == 2560 &&
              prefill_one_pass_max(2048, true, 2000 * M) == 2048,
              "prefill_one_pass_max extends one-pass scratch to 2560 rows on partial-resident or <1.5 GB free cards");
        check(select_prefill_reserve_bytes(false, 1000, false) == 256 * M && select_prefill_reserve_bytes(false, 1000, true) == 384 * M &&
              select_prefill_reserve_bytes(false, 1000, false, false) == 320 * M && select_prefill_reserve_bytes(false, 1000, true, false) == 512 * M &&
              select_prefill_reserve_bytes(true, 512, false, false) == 512 * M,
              "select_prefill_reserve_bytes reserves 256/384 MB on sm_80+, 320/512 MB on sm_70 Volta, and respects explicit --prefill-reserve-mb");
    }
    {   // FITQ admission rules
        check(fitq_admission_error(FitqAdmission{}) == nullptr, "single-GPU single-slot sm_80+ FITQ admitted");
        FitqAdmission a; a.has_mma = false;
        check(fitq_admission_error(a) != nullptr, "FITQ refuses pre-sm_80");
        a = FitqAdmission{}; a.mixed_shards = true;
        check(fitq_admission_error(a) != nullptr, "FITQ refuses mixed GGUF shards");
        a = FitqAdmission{}; a.split_experts = true;
        check(fitq_admission_error(a) != nullptr, "FITQ refuses --split experts");
        a = FitqAdmission{}; a.unsupported_split_world = true;
        check(fitq_admission_error(a) != nullptr, "FITQ refuses --split layer with tp_world != 2");
        a = FitqAdmission{}; a.multi_slot = true;
        check(fitq_admission_error(a) != nullptr, "FITQ refuses multi-slot");
        a = FitqAdmission{}; a.external_draft = true;
        check(fitq_admission_error(a) != nullptr, "FITQ refuses external drafters / --self-spec");
        a = FitqAdmission{}; a.unsupported_manifest = true;
        check(fitq_admission_error(a) != nullptr, "FITQ refuses hot/cold manifests and loop adapters");

        check(!split_blocks_mtp_graph(false, false, true) &&
              !split_blocks_mtp_graph(true, true, true) &&
              split_blocks_mtp_graph(true, true, false) &&
              split_blocks_mtp_graph(true, false, true),
              "split_blocks_mtp_graph allows MTP graphs on last rank in head_only --split layer");
        check(split_full_step_graph_ok(true, true, true, 2, false, false, false) &&
              !split_full_step_graph_ok(false, true, true, 2, false, false, false) &&
              !split_full_step_graph_ok(true, false, true, 2, false, false, false) &&
              !split_full_step_graph_ok(true, true, false, 2, false, false, false) &&
              !split_full_step_graph_ok(true, true, true, 3, false, false, false) &&
              !split_full_step_graph_ok(true, true, true, 2, true, false, false) &&
              !split_full_step_graph_ok(true, true, true, 2, false, true, false) &&
              !split_full_step_graph_ok(true, true, true, 2, false, false, true),
              "split_full_step_graph_ok admits only 2-GPU head_only spec decode without rows_to_all/loop/capture");
        check(split_greedy_head_ok(false, false, 1) &&
              split_greedy_head_ok(true, true, 2) &&
              !split_greedy_head_ok(true, false, 2) &&
              !split_greedy_head_ok(true, true, 3),
              "split_greedy_head_ok enables greedy head in 1-GPU and 2-GPU head_only split");
        check(trunk_layer_of("blk.0.attn_qkv.weight", 40) == 0 &&
              trunk_layer_of("blk.39.ffn_down_shexp.weight", 40) == 39 &&
              trunk_layer_of("blk.40.nextn.eh_proj_embd.weight", 40) == -1 &&
              trunk_layer_of("output.weight", 40) == -1 &&
              trunk_layer_of("blk..weight", 40) == -1 &&
              trunk_layer_of("blk.1a.weight", 40) == -1,
              "trunk_layer_of parses only valid trunk layer indices");
        const int dummy_arena = 0;
        check(!keep_request_graphs(42, 42, -1, 3, nullptr, &dummy_arena, false) &&
              keep_request_graphs(42, 42, 3, 3, &dummy_arena, &dummy_arena, false) &&
              keep_mtp_graphs(true, 3, 3, &dummy_arena, &dummy_arena),
              "decoupled mtp_graphs stays valid when full_graphs was never captured under --split layer");
        for (const int cap : {1024, 4096, 16384, 262144, 1048576}) {
            const int64_t positions = mrope_table_positions(cap);
            check(graph_prepare_rope_last(0, 1, cap) < positions &&
                  graph_prepare_rope_last(cap - 1, 1, cap) < positions &&
                  graph_prepare_rope_last(cap - 8, 8, cap) < positions &&
                  graph_prepare_rope_last(cap, 0, cap) == positions - 1,
                  "graph_prepare_rope_last stays strictly inside mrope_table_positions for all valid decode/verify steps");
        }
        check(small_card_auto_keep_bytes(false) == (size_t(512) << 20) &&
              small_card_auto_keep_bytes(true) == (size_t(864) << 20),
              "small_card_auto_keep_bytes reserves 352 MiB extra when DFlash2 is loaded");
        check(small_card_mtp_slots(false, 128, 8) == 128 &&
              small_card_mtp_slots(false, 128, 23) == 128 &&
              std::string(flashnext_layer_profile(40, 128)) == std::string(flashnext_layer_profile(40, 256)) &&
              !std::string(flashnext_layer_profile(40, 128)).empty(),
              "REAP-128E: Volta MTP bank clamps to 128/128 experts and 40x128 shares the Qwen4 layer entropy profile");
        {
            const size_t MB = size_t(1) << 20;
            check(is_auto_kv_pick(sel_builtin_auto_kv(3500 * MB, 22000 * MB, 12500 * MB, 9800 * MB, true, 1048576, true), "qsa-q8q4"),
                  "16 GB REAP-128E at 1M context: auto-KV selects qsa-q8q4 + host_kv when all experts fit");
            check(is_auto_kv_pick(sel_builtin_auto_kv(3500 * MB, 22000 * MB, 12500 * MB, 9800 * MB, false, 1048576, true, false, true), "bf16") &&
                  is_auto_kv_pick(sel_builtin_auto_kv(3500 * MB, 22000 * MB, 12500 * MB, 9800 * MB, true, 131072, true, false, true), "bf16") &&
                  is_auto_kv_pick(sel_builtin_auto_kv(3500 * MB, 22000 * MB, 12500 * MB, 9800 * MB, true, 1048576, false, false, true), "bf16"),
                  "--exact on: fn_select_auto_kv keeps BF16 host K/V when nothing fits (a lossy KV is an exact conflict)");
            check(is_auto_kv_pick(sel_builtin_auto_kv(3500 * MB, 22000 * MB, 12500 * MB, 9800 * MB, false, 1048576, true), "qsa-q8") &&
                  is_auto_kv_pick(sel_builtin_auto_kv(3500 * MB, 22000 * MB, 12500 * MB, 9800 * MB, true, 131072, true), "qsa-q8") &&
                  is_auto_kv_pick(sel_builtin_auto_kv(3500 * MB, 22000 * MB, 12500 * MB, 9800 * MB, true, 1048576, false), "qsa-q8"),
                  "--exact off: no BF16 fallback; q8 with host K/V when no device format fits");
            // .188 3090 driving the display (12-16): all banks + working room fit, a full 140K context beside them does not
            check(is_auto_kv_pick(sel_builtin_auto_kv(0, 3590 * MB, 3470 * MB, 3448 * MB, false, 140000, false, true), "qsa-q8", true) &&
                  is_auto_kv_pick(sel_builtin_auto_kv(0, 3590 * MB, 3470 * MB, 3448 * MB, false, 140000, false, false), "qsa-q8") &&
                  is_auto_kv_pick(sel_builtin_auto_kv(0, 3590 * MB, 3470 * MB, 3448 * MB, true, 140000, false, true), "qsa-q8") &&
                  is_auto_kv_pick(sel_builtin_auto_kv(0, 3590 * MB, 3470 * MB, 3448 * MB, false, 1048576, false, true), "qsa-q8") &&
                  is_auto_kv_pick(sel_builtin_auto_kv(0, 3590 * MB, 3470 * MB, 3448 * MB, false, 140000, false, true, true), "bf16") &&
                  is_auto_kv_pick(sel_builtin_auto_kv(4000 * MB, 3590 * MB, 1900 * MB, 1300 * MB, false, 140000, true, true), "bf16"),
                  "auto kv: device qsa-q8 (banks borrowed) instead of BF16 host K/V when every bank + working room fits");
            check(is_auto_kv_pick(sel_builtin_auto_kv(1500 * MB, 3590 * MB, 1900 * MB, 1300 * MB, false, 140000, false, true, false, 400 * MB), "qsa-q8", true) &&
                  is_auto_kv_pick(sel_builtin_auto_kv(2000 * MB, 3590 * MB, 1900 * MB, 1300 * MB, false, 140000, false, true, false, 400 * MB), "qsa-q8", true) &&
                  is_auto_kv_pick(sel_builtin_auto_kv(2500 * MB, 3590 * MB, 1900 * MB, 1300 * MB, false, 140000, false, true, false, 2000 * MB), "qsa-q8") &&
                  is_auto_kv_pick(sel_builtin_auto_kv(1500 * MB, 3590 * MB, 1900 * MB, 1300 * MB, false, 140000, false, true, true, 400 * MB), "qsa-q8q4"),
                  "auto kv: a q8 / q8q4 pick with host K/V becomes device qsa-q8 (banks borrowed) when every bank fits");
            check(small_card_max_chunk(true, 16384, 32768) == 16384 &&
                  small_card_max_chunk(false, 16384, 32768) == 32768 &&
                  !small_card_borrows_all_banks(true, true, 20465, 16384, true) &&
                  small_card_borrows_all_banks(true, false, 20465, 16384, true),
                  "full-resident 16 GB small card caps chunk at engine_chunk and avoids evicting all 40 banks on multi-chunk prompts");
            bool slices_ok = true;
            for (int nb = 32; nb <= 4096 && slices_ok; ++nb) {
                int sum = 0;
                for (int rem = nb; rem > 0;) {
                    const int sn = qsa_host_gather_slice(rem);
                    if (sn < 32 || sn > 64) { slices_ok = false; break; }
                    sum += sn;
                    rem -= sn;
                }
                if (sum != nb) slices_ok = false;
            }
            check(slices_ok && qsa_host_gather_slice(2048) == 64 && qsa_host_gather_slice(95) == 47,
                  "qsa_host_gather_slice decomposes every prefill QSA batch >= 32 into Tensor-Core [32, 64] slices");
            check(kv_reads_per_query(true) && !kv_reads_per_query(false),
                  "a VMM K/V buffer reads QSA picks per query (in place and gathered give the same bits)");
            check(!keep_copy_history(true) && keep_copy_history(false),
                  "--exact on: no copy drafts from earlier requests (the same request gives the same text whatever ran before)");
            check(keep_copy_history(true, 1) && !keep_copy_history(false, 0),
                  "--draft-history on|off overrides the --exact default (#241: repeated prompts 128 -> 247 tok/s)");
            check(prefill_gathers(true) && !prefill_gathers(false),
                  "a prompt slice gathers only when a cell it can reach is in host memory (else in place, independent of the slice)");
        }
    }
    {   // presence_penalty window: the last lastn tokens in front of a verify row (output tail, then the drafts)
        const std::vector<int> win{11, 12, 13, 14};           // output tail, lastn = 4
        const int block[] = {14, 21, 22, 23, 24, 25, 26};     // block[0] = last output token, then six drafts
        check(presence_window_has(win, nullptr, 0, 4, 11) && !presence_window_has(win, nullptr, 0, 4, 21),
              "presence window: row 0 sees the output tail only");
        check(presence_window_has(win, block, 2, 4, 13) && !presence_window_has(win, block, 2, 4, 12) &&
              presence_window_has(win, block, 2, 4, 21) && !presence_window_has(win, block, 2, 4, 23),
              "presence window: row 2 = two output tokens and drafts 1..2, never a later draft");
        check(!presence_window_has(win, block, 4, 4, 14) && presence_window_has(win, block, 4, 4, 21),
              "presence window: row == lastn holds drafts only");
        // a block longer than the window: the oldest drafts leave it too (and nothing is read in front of win)
        check(!presence_window_has(win, block, 6, 4, 21) && !presence_window_has(win, block, 6, 4, 22) &&
              presence_window_has(win, block, 6, 4, 23) && presence_window_has(win, block, 6, 4, 26) &&
              !presence_window_has(win, block, 6, 4, 14),
              "presence window: row > lastn keeps the last lastn drafts only");
        check(presence_window_has({}, block, 6, 1, 26) && !presence_window_has({}, block, 6, 1, 25),
              "presence window: lastn 1 with no output yet");
        // whole-output window (lastn 0): every draft in front of the row counts, the output is the caller's lookup
        check(presence_window_has({}, block, 6, 0, 21) && !presence_window_has({}, block, 2, 0, 23) &&
              !presence_window_has({}, block, 6, 0, 14) && !presence_window_has({}, nullptr, 0, 0, 14),
              "presence window: lastn 0 counts all drafts in front of the row");
    }
    {
        // 16 GB V100: a 5-token decode-step tail after 2048-row chunks, banks lent, MTP bank cleared -> restore first
        check(restore_mtp_before_step_chunk(5, true, true), "MTP bank restored before a decode-step tail");
        check(!restore_mtp_before_step_chunk(2048, true, true), "layer-major chunk: no MTP restore");
        check(restore_mtp_before_step_chunk(8, true, true), "the piece that ends the kept message, first of a resumed prompt: MTP bank restored");
        check(!restore_mtp_before_step_chunk(5, false, true), "banks not lent: no MTP restore");
        check(!restore_mtp_before_step_chunk(5, true, false), "MTP bank present: no restore");
    }
    {
        // #203: 4 layer ranks, rank 2 short of memory for the prefill plan. Every rank votes once; the short rank keeps
        // its own error, the others refuse with an out-of-memory error (tqserve requeues it), none runs the forward.
        const bool short_rank[4] = {false, false, true, false};
        int votes = 0;
        auto min_all = [&](int & ok) { ++votes; for (bool sr : short_rank) ok = std::min(ok, sr ? 0 : 1); };
        for (int r = 0; r < 4; ++r) {
            std::string what;
            bool ran_on = false;
            try {
                agree_split_setup(min_all, [&] {
                    if (short_rank[r]) throw std::runtime_error("prefill plan: 11715 MB needed, 11318 MB free after releasing 0 banks");
                });
                ran_on = true;
            } catch (const std::exception & e) { what = e.what(); }
            check(!ran_on, "split setup vote: no rank runs past a refusal on rank 2 (#203)");
            check(r == 2 ? what.rfind("prefill plan: 11715", 0) == 0 : what == kSplitPeerRefused,
                  "split setup vote: the short rank keeps its error, the others refuse together (#203)");
            check(what.find("out of memory") != std::string::npos || what.find(" MB needed, ") != std::string::npos,
                  "split setup vote: every rank's error is one tqserve requeues (#203)");
        }
        check(votes == 4, "split setup vote: one vote per rank (#203)");
        bool all_ran = true;
        for (int r = 0; r < 4; ++r) {
            try { agree_split_setup([](int &) {}, [] {}); } catch (...) { all_ran = false; }
        }
        check(all_ran, "split setup vote: every rank fits -> every rank runs (#203)");
    }
    {
        // Quantized K/V dense side buffer caps & accept_tree gather bounds (Xid 31 OOB past dense_cap)
        const auto caps = dense_kv_caps(140000, 2048);
        check(caps.read_rows == 2112 && caps.alloc_rows == 2112 + kFullStepMaxN,
              "dense_kv_caps: read limit 2112, alloc adds one max tree verify block (16 rows)");
        const auto tight = dense_kv_caps(2000, 2048);
        check(tight.read_rows == 2000 && tight.alloc_rows == 2000,
              "dense_kv_caps: short context clamps both read and alloc to kv_cap");
        const auto zero = dense_kv_caps(0, 2048);
        check(zero.read_rows == 0 && zero.alloc_rows == 0, "dense_kv_caps: zero kv_cap -> 0");
        // Example crossing read_rows: pos0=2100, n=13, path {0,3,5,8,12} -> pos0+12=2112 < alloc 2128 -> must gather
        check(accept_gather_dense_kv(2100, 12, caps.read_rows, caps.alloc_rows),
              "accept_gather_dense_kv: pos0=2100 path ending at 12 fits alloc_rows=2128 and gathers cleanly");
        // Last readable row pos0=2111 with max_col=15 -> 2126 < 2128 -> gathers cleanly
        check(accept_gather_dense_kv(2111, 15, caps.read_rows, caps.alloc_rows),
              "accept_gather_dense_kv: pos0=2111 max_col=15 fits alloc_rows=2128");
        // At and past read_rows (2112, 2120): no later dense reader uses these rows -> skip gather
        check(!accept_gather_dense_kv(2112, 1, caps.read_rows, caps.alloc_rows),
              "accept_gather_dense_kv: pos0=2112 skips dense_k/dense_v");
        check(!accept_gather_dense_kv(2120, 7, caps.read_rows, caps.alloc_rows),
              "accept_gather_dense_kv: pos0=2120 skips dense_k/dense_v");
        // Defensive alloc bound check: even if pos0 < read_rows, never allow pos0 + max_col >= alloc_rows
        check(!accept_gather_dense_kv(2100, 12, 2112, 2112),
              "accept_gather_dense_kv: rejects when alloc_rows lacks headroom (old main bug)");
        check(!accept_gather_dense_kv(-1, 2, caps.read_rows, caps.alloc_rows) &&
              !accept_gather_dense_kv(0, -1, caps.read_rows, caps.alloc_rows) &&
              !accept_gather_dense_kv(0, 1, 0, 0),
              "accept_gather_dense_kv: invalid indices or zero caps -> false");
    }
    {
        // word table given back after the prep skipped the host rows: the kept rows are the gathered ones, not what was there
        std::vector<float> rows, kept(4, -1.f); int gathers = 0;
        const auto gather = [&] { ++gathers; return std::vector<float>{1.f, 2.f, 3.f, 4.f}; };
        tqllm::flashnext::fill_prompt_rows(rows, kept.data(), gather);
        check(gathers == 1 && kept == std::vector<float>({1.f, 2.f, 3.f, 4.f}) && rows == kept, "fill_prompt_rows: empty prep is gathered before the copy");
        rows = {5.f, 6.f, 7.f, 8.f};
        tqllm::flashnext::fill_prompt_rows(rows, kept.data(), gather);
        check(gathers == 1 && kept == rows, "fill_prompt_rows: rows of the prep are copied, not gathered again");
        tqllm::flashnext::fill_prompt_rows(rows, nullptr, gather);
        check(gathers == 1 && rows.size() == 4, "fill_prompt_rows: nothing kept");
    }
    {
        using tqllm::flashnext::card_gathers_rows;
        check(card_gathers_rows(true, false, false, false, false), "card_gathers_rows: the word table is on the card");
        check(!card_gathers_rows(false, false, false, false, false) && !card_gathers_rows(true, true, false, false, false) &&
              !card_gathers_rows(true, false, true, false, false) && !card_gathers_rows(true, false, false, true, false) &&
              !card_gathers_rows(true, false, false, false, true), "card_gathers_rows: no table, two cards, hot map, images or kept rows: the host does");
    }
    {   // Sampled draft tree pick(): siblings at same depth draw at pos0 + depth (not row), and presence_penalty counts ancestors only.
        const int block[4] = {10, 20, 30, 40}, parents[4] = {-1, 0, 0, 2}, depths[4] = {0, 1, 1, 2};
        check(pick_draw_index(100, depths, 0) == 100u && pick_draw_index(100, depths, 1) == 101u &&
              pick_draw_index(100, depths, 2) == 101u && pick_draw_index(100, depths, 3) == 102u &&
              pick_draw_index(100, depths, 2) != pick_draw_index(100, nullptr, 2),
              "pick() tree draw index: siblings at depth 1 both draw at pos0 + 1 (not row index 2)");
        const std::vector<int> win{5, 6, 10};
        std::vector<int> path;
        tree_ancestor_path(block, parents, 2, path);  // sibB: {10, 30}
        check(path == std::vector<int>({10, 30}) && !presence_window_has(win, path.data(), int(path.size()) - 1, 64, 20) &&
              presence_window_has(win, block, 2, 64, 20) && presence_window_has(win, path.data(), int(path.size()) - 1, 64, 30),
              "pick() presence penalty: sibB ignores sibling 20 (old flat window penalized it) and sees own token 30");
        tree_ancestor_path(block, parents, 3, path);  // child of sibB: {10, 30, 40}
        check(path == std::vector<int>({10, 30, 40}) && !presence_window_has(win, path.data(), int(path.size()) - 1, 64, 20) &&
              presence_window_has(win, path.data(), int(path.size()) - 1, 64, 30),
              "pick() presence penalty: child of sibB penalizes ancestor 30 and not uncle 20");
    }
    failures += test_decode_rules_kv_keep();
    std::printf("decode rules: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
