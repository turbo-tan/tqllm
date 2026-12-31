// Memory-plan kv_host_keep and sampled-head decode rules (linked into test-decode-rules).
#include "models/qwen/qwen4exp/reply_step.hpp"
#include "models/qwen/qwen4exp/decode_rules.hpp"
#include "models/qwen/qwen4exp/fn_kv_rules.hpp"
#include "models/qwen/qwen4exp/memory_plan.hpp"
#include "models/qwen/qwen4exp/prefill_plan.hpp"
#include <cstdio>
#include <string>

using namespace tqllm::flashnext;

int test_decode_rules_kv_keep() {
    int failures = 0;
    auto check = [&](bool ok, const std::string & what) {
        if (!ok) {
            std::printf("FAIL %s\n", what.c_str());
            ++failures;
        }
    };

    {   // full_step_warm_tag must distinguish sampled_head and host_kv transitions so warmup runs before capture.
        const int tp = full_step_warm_tag(8, false, 3, true, false, false, 1, true);
        const int ts = full_step_warm_tag(8, false, 3, true, false, true, 1, true);
        const int tg = full_step_warm_tag(8, false, 3, true, true, false, 1, true);
        const int th = full_step_warm_tag(8, true, 3, true, false, false, 1, true, true);
        const int td = full_step_warm_tag(8, true, 3, true, false, false, 1, true, false);
        check(tp != ts && ts != tg && tp != tg && th != td, "full_step_warm_tag: sampled_head and host_kv distinct");
    }
    {   // sample_head_topk_budget: int64 arithmetic prevents signed int overflow when top_k == INT_MAX with presence > 0.
        check(sample_head_topk_budget(0.8f, 20, 0.f, 64, 128) == 20 && sample_head_topk_budget(0.8f, 20, 0.5f, 64, 128) == 84 &&
              sample_head_topk_budget(0.8f, 100, 0.5f, 64, 128) == 0 && sample_head_topk_budget(0.8f, 2147483647, 0.5f, 64, 128) == 0 &&
              sample_head_topk_budget(0.8f, 20, 0.5f, 0, 128) == 0 && sample_head_topk_budget(0.f, 20, 0.f, 64, 128) == 0,
              "sample_head_topk_budget: exact cap and INT_MAX + presence overflow guard");
    }

    // Memory-plan kv_host_keep: Qwen4-35B-A3B shape (10 trunk QSA layers, kv_heads=2, head_dim=256, index_dim=128, 256 experts, top-8).
    MemShape q4{};
    q4.attention_layers = 10;
    q4.kv_heads = 2;
    q4.head_dim = 256;
    q4.index_dim = 128;
    q4.experts = 256;
    q4.topk = 8;
    q4.kv_pos_bytes = 832;  // qsa-q8q4: 544 B key + 288 B value per position

    const size_t row_all = size_t(q4.attention_layers) * q4.kv_pos_bytes;

    // 1. Full-bank 16 GB card (TQX_mini: 256/256 slots fit, ~5816 MiB free after banks + DFlash2):
    //    computed purely from memory-plan bytes (no fixed 131072 cap), keeps 131K+ on device without host eviction.
    {
        MemRun r{};
        r.context = 262144;
        r.kv_host = true;
        r.small_card = true;
        r.dflash = true;
        r.sequences = 1;
        const size_t free_after_banks = 5816 * kMiB;
        const size_t seq_fixed = 192 * kMiB;
        const int keep = plan_kv_host_keep(q4, r, free_after_banks, 256, seq_fixed);
        check(!kv_host_moves(131536, size_t(keep), 1) && !kv_host_moves(132771, size_t(keep), 1),
              "16 GB full-bank TQX_mini keeps 131K and follow-up turn on device (got keep=" + std::to_string(keep) + ")");

        // Pure memory-plan proportionality (no fixed token ceiling): adding exact bytes for 20,000 device rows
        // lifts keep by 10,000 rows (since peak resident window is 2 * keep).
        const size_t add_rows = 20000;
        const int keep_more = plan_kv_host_keep(q4, r, free_after_banks + add_rows * row_all, 256, seq_fixed);
        check(keep_more - keep == int(add_rows / 2),
              "plan_kv_host_keep scales linearly with memory-plan free bytes (delta=" + std::to_string(keep_more - keep) + ")");

        // Explicit TQFN_KV_HOST_KEEP env or MemRun::kv_host_keep override always wins.
        check(plan_kv_host_keep(q4, r, free_after_banks, 256, seq_fixed, 0, 0, 1, "24576") == 24576 &&
              plan_kv_host_keep(q4, r, free_after_banks, 256, seq_fixed, 0, 0, 1, "0") == 0,
              "explicit TQFN_KV_HOST_KEEP overrides memory-plan keep");
        MemRun r_ovr = r;
        r_ovr.kv_host_keep = 32768;
        check(plan_kv_host_keep(q4, r_ovr, free_after_banks, 256, seq_fixed) == 32768,
              "explicit MemRun::kv_host_keep overrides memory-plan keep");
    }

    // 2. Partial-bank 16 GB card (TQX_M: 12248 MiB free without banks, 54.1 MiB/slot -> 210/256 slots, ~876 MiB free):
    //    keeps 210 slots/layer and baseline 16384 kv_host_keep (zero bank slot regression).
    {
        MemRun r{};
        r.context = 262144;
        r.kv_host = true;
        r.small_card = true;
        r.dflash = true;
        const SlotPlan sp = auto_slot_plan(q4, r, 12248 * kMiB, size_t(54.1 * double(kMiB)), 0);
        check(sp.slots == 210, "16 GB partial-bank TQX_M keeps 210 slots/layer (got " + std::to_string(sp.slots) + ")");
        const int keep_partial = plan_kv_host_keep(q4, r, 876 * kMiB, sp.slots, 192 * kMiB);
        const int keep_partial_room = plan_kv_host_keep(q4, r, 4096 * kMiB, sp.slots, 192 * kMiB);
        check(keep_partial == kKvHostKeepSmallCard && keep_partial_room == kKvHostKeepSmallCard,
              "partial-bank load never expands kv_host_keep above small-card 16384");
        // Borderline full-bank load with no surplus above reserve stays at baseline 16384 without underflow.
        check(plan_kv_host_keep(q4, r, 900 * kMiB, 256, 192 * kMiB) == kKvHostKeepSmallCard,
              "tight full-bank load with zero surplus keeps baseline 16384");
    }

    // 3. Growing chat past the computed device K/V limit: once length passes 2 * keep, VMM was enabled at allocation
    //    time and kv_host_moves / kv_chunk_moves spill oldest pages to host while resident K/V fits inside surplus.
    {
        MemRun r{};
        r.context = 262144;
        r.kv_host = true;
        r.small_card = true;
        r.dflash = true;
        const size_t tight_free = 3072 * kMiB;
        const size_t seq_fixed = 192 * kMiB;
        const int keep = plan_kv_host_keep(q4, r, tight_free, 256, seq_fixed);
        check(keep > kKvHostKeepSmallCard && 2 * keep < r.context,
              "tighter 16 GB budget yields intermediate keep where 262K chat spills mid-growth (keep=" + std::to_string(keep) + ")");
        // Both sm_80+ and sm_70 enable VMM pages because max_rows (262144) > 2 * keep.
        check(kv_vmm_pages(true, size_t(r.context), size_t(keep), 1, false) &&
              kv_vmm_pages(false, size_t(r.context), size_t(keep), 1, false),
              "VMM K/V pages enabled on both sm_80+ and sm_70 whenever context can grow past 2 * keep");
        const size_t within = size_t(2 * keep);
        const size_t grown = within + 8192;
        const size_t dev_share = kv_device_rows(size_t(keep), 16384);
        check(!kv_host_moves(within, size_t(keep), 1) && kv_host_moves(grown, size_t(keep), 1),
              "chat stays on card up to 2 * keep and triggers kv_to_host once it grows past 2 * keep");
        check(kv_chunk_moves(grown, grown + 16384, dev_share, size_t(keep), 1),
              "multi-chunk prefill past device share + 2 * keep spills old pages mid-prompt");
        const size_t k_page_rows = kKvPageBytes / 544;
        check(kv_host_front(grown, size_t(keep), k_page_rows) > 0,
              "kv_host_front demotes leading VMM pages once chat grows past 2 * keep");
        // Peak resident device K/V + reserve + fixed state never exceeds free_after_banks.
        const size_t peak_kv = kv_device_rows(size_t(keep), kPrefillChunkMax) * row_all;
        check(peak_kv + context_keep(q4, r).reserve + seq_fixed <= tight_free,
              "peak resident device K/V plus reserve and fixed state fits within post-bank free VRAM");
    }

    // 4. Multi-user (--np 2 / second user joining + parked conversation eviction via kKeptKvKeepRows):
    //    per-slot kv_host_keep scales down by sequences, and parked conversations still spill via kKeptKvKeepRows.
    {
        const size_t free_after_banks = 5816 * kMiB;
        const size_t seq_fixed = 180 * kMiB;
        MemRun r1{};
        r1.context = 262144;
        r1.kv_host = true;
        r1.small_card = true;
        r1.dflash = true;
        r1.sequences = 1;

        MemRun r2 = r1;
        r2.sequences = 2;
        r2.caching = true;
        r2.dflash = false;

        const int keep1 = plan_kv_host_keep(q4, r1, free_after_banks, 256, seq_fixed);
        const int keep2 = plan_kv_host_keep(q4, r2, free_after_banks, 256, seq_fixed, /*mtp_attn_layers=*/1);
        check(keep2 > kKvHostKeepSmallCard && keep2 * 2 < keep1,
              "--np 2 scales per-slot kv_host_keep down below half of --np 1 (keep1=" +
              std::to_string(keep1) + ", keep2=" + std::to_string(keep2) + ")");

        const size_t row_with_mtp = row_all + size_t(2 * q4.kv_heads * q4.head_dim * 2);
        const size_t both_active_kv = 2 * (size_t(2) * size_t(keep2)) * row_with_mtp;
        check(both_active_kv + 2 * seq_fixed + context_keep(q4, r2).reserve <= free_after_banks,
              "two concurrently active --np 2 users at 2 * keep2 fit beside multi-slot reserve");

        // User 1 finishes a 57K chat (< 2 * keep2, so still on device) and parks in slot 0; User 2 joins in slot 1:
        // VMM pages were enabled (even if 2 * keep2 >= context on sm_70, keeps_others=true enables VMM),
        // and request-shortfall demotion uses kKeptKvKeepRows (8192) so User 1 spills old pages to host RAM.
        check(kv_vmm_pages(false, 131072, 262144, 1, true),
              "kept multi-user slot always gets VMM pages even when keep exceeds slot context");
        check(!kv_host_moves(57000, size_t(keep2), 1) &&
              kv_host_moves(57000, kKeptKvKeepRows, 1) &&
              kv_host_front(57000, kKeptKvKeepRows, kKvPageBytes / 544) > 0,
              "parked 57K conversation stays on card while solo, then demotes past 8192 rows when second user needs room");
    }

    // 5. Device-resident VMM buffer skips QsaGather in decode while [0, reach) is on device, and enables it once spilled;
    //    2-GPU --split layer with explicit manifest slots=256 caps per-rank keep so fit_max_slots never falsely throws.
    {
        check(!qsa_use_host_gather(/*host_in_reach=*/false, 16, true, true, false, 1) &&
              qsa_use_host_gather(/*host_in_reach=*/true, 16, true, true, false, 1),
              "decode skips QsaGather when all reachable VMM rows are on device and enables it once host pages enter reach");

        MemShape q4_half = q4;
        q4_half.attention_layers = 5;  // 2-GPU --split layer: 5 of 10 QSA layers per rank
        MemRun rs{};
        rs.context = 262144;
        rs.kv_host = true;
        rs.small_card = false;
        rs.sequences = 1;
        const size_t free_per_rank = 6400 * kMiB;
        int rank_keep = plan_kv_host_keep(q4_half, rs, free_per_rank, 256, 180 * kMiB, 1, 0, /*kv_cards=*/2);
        rank_keep = bound_split_explicit_kv_keep(rank_keep, q4, rs, free_per_rank, 256, /*split=*/true, /*slots_auto=*/false);
        MemRun rs_eff = rs;
        rs_eff.kv_host_keep = rank_keep;
        const ContextKeep ck = context_keep(q4, rs_eff);
        check(rank_keep > kKvHostKeepDefault && fit_max_slots(ck, free_per_rank, false, false, 256, 12000 * kMiB) == -1,
              "2-GPU --split layer explicit slots=256 expands kv_host_keep while satisfying fit_max_slots (keep=" +
              std::to_string(rank_keep) + ")");

        // Prefill plan (kv_plan_buffer_rows) and KvBuf share allocation (kv_alloc_buffer_rows) must count the same
        // world-scaled device rows under --split layer (world = 2), including partial-bank loads at baseline keep=65536.
        for (size_t keep_rows : {size_t(65536), size_t(rank_keep)}) {
            const size_t raw_plan = kv_plan_buffer_rows(keep_rows, /*world=*/2, kPrefillChunkMax);
            check(raw_plan == kv_device_rows(kv_host_keep(keep_rows, 2), kPrefillChunkMax) &&
                  raw_plan - kv_plan_buffer_rows(keep_rows, /*world=*/1, kPrefillChunkMax) == 2 * keep_rows,
                  "2-GPU --split layer kv_plan_buffer_rows scales keep by world=2 (raw_plan=" + std::to_string(raw_plan) + ")");
            for (size_t cap_rows : {size_t(262144), size_t(524288)}) {
                const size_t planned_cap = std::min(cap_rows, raw_plan);
                const size_t alloc_share = kv_alloc_buffer_rows(cap_rows, keep_rows, /*world=*/2);
                const size_t alloc_plan = kv_alloc_buffer_rows(cap_rows, keep_rows, /*world=*/2, 320000);
                check(planned_cap == alloc_share &&
                      alloc_plan == std::min(cap_rows, std::max<size_t>(raw_plan, 320000)),
                      "2-GPU --split layer planned K/V rows match allocated buffer share (keep=" +
                      std::to_string(keep_rows) + ", cap=" + std::to_string(cap_rows) + ", planned=" +
                      std::to_string(planned_cap) + ", alloc=" + std::to_string(alloc_share) + ")");
            }
        }
    }

    // 6. Volta (sm_70, mma_m16n8 = false) lazy VMM preservation and dense_kv_caps() BF16 growth beyond warm-up:
    //    --kv qsa-q8 (1088 B/pos), --context 262144, --qsa-from 262144 adds 5,100 MiB of dense BF16 growth beyond the
    //    1,024-row warm-up, leaving no surplus above 6,400 MiB free; and at default --qsa-from 2048 on Volta, keep
    //    never expands to a value that switches kv_vmm_pages(false, ...) off.
    {
        MemShape q4_q8 = q4;
        q4_q8.kv_pos_bytes = 1088;  // qsa-q8: 544 B key + 544 B value per position
        MemRun rv{};
        rv.context = 262144;
        rv.kv_host = true;
        rv.small_card = false;
        rv.caching = true;
        rv.sequences = 1;
        rv.qsa_from = 262144;
        rv.mma_m16n8 = false;

        const int keep_qsa_full = plan_kv_host_keep(q4_q8, rv, 6400 * kMiB, 256, 192 * kMiB);
        MemRun rv_sm80 = rv;
        rv_sm80.mma_m16n8 = true;
        const int keep_qsa_full_sm80 = plan_kv_host_keep(q4_q8, rv_sm80, 6400 * kMiB, 256, 192 * kMiB);

        MemRun rv_def = rv;
        rv_def.qsa_from = 2048;
        const int keep_volta_def = plan_kv_host_keep(q4_q8, rv_def, 6400 * kMiB, 256, 192 * kMiB);

        check(keep_qsa_full == 65536 && keep_qsa_full_sm80 == 65536 &&
              kv_vmm_pages(false, 262144, size_t(keep_qsa_full), 1, false) &&
              keep_volta_def > 65536 &&
              kv_vmm_pages(false, 262144, size_t(keep_volta_def), 1, false),
              "Volta and dense_kv_caps(): --qsa-from 262144 charges 5100 MiB BF16 growth (keep=" +
              std::to_string(keep_qsa_full) + ") and Volta default preserves lazy VMM (keep=" +
              std::to_string(keep_volta_def) + ")");
    }

    // 7. Uneven --split layer cards (16/24 GiB) with partial banks or budget_gb eviction:
    //    only actual 100% resident owned banks qualify, and when any rank is ineligible every rank preserves its own
    //    local baseline (32,768 on 24 GiB rank, 16,384 on 16 GiB rank) instead of lowering 32,768 -> 16,384 via split_min.
    {
        MemShape q4_bf16 = q4;
        q4_bf16.kv_pos_bytes = 0;
        MemShape q4_bf16_half = q4_bf16;
        q4_bf16_half.attention_layers = 5;

        MemRun r16{};
        r16.context = 262144;
        r16.kv_host = true;
        r16.small_card = true;
        MemRun r24{};
        r24.context = 262144;
        r24.kv_host = true;
        r24.small_card = false;

        const int base16 = default_kv_host_keep(true, nullptr, 0);
        const int base24 = default_kv_host_keep(false, nullptr, 0);

        auto resolve_pair = [](RankKvKeepVote v0, RankKvKeepVote v1, const char * env = nullptr) {
            // Simulate lockstep split_min collectives round-by-round so dependent collectives see prior reductions.
            std::vector<int> mins;
            int out0 = 0, out1 = 0;
            for (size_t round = 0;; ++round) {
                int c0 = 0, c1 = 0, next0 = 0, next1 = 0;
                bool more0 = false, more1 = false;
                out0 = resolve_rank_kv_host_keep(v0, true, env, [&](int & x) {
                    if (size_t(c0) < mins.size()) x = mins[size_t(c0)];
                    else if (size_t(c0) == mins.size()) { next0 = x; more0 = true; }
                    ++c0;
                });
                out1 = resolve_rank_kv_host_keep(v1, true, env, [&](int & x) {
                    if (size_t(c1) < mins.size()) x = mins[size_t(c1)];
                    else if (size_t(c1) == mins.size()) { next1 = x; more1 = true; }
                    ++c1;
                });
                if (!more0 && !more1) break;
                mins.push_back(std::min(next0, next1));
            }
            return std::pair<int, int>{out0, out1};
        };

        // Case 7a: slots=128 on simulated 16/24 GiB ranks (neither rank holds full banks), asymmetric partial/full,
        // full banks where smaller rank's candidate (< 32,768) would lower larger rank, and valid joint expansion.
        const int p16_partial = plan_kv_host_keep(q4_bf16_half, r16, 2048 * kMiB, 128, 180 * kMiB, 0, 0, 1);
        const int p24_partial = plan_kv_host_keep(q4_bf16_half, r24, 6144 * kMiB, 128, 180 * kMiB, 0, 0, 2);
        const int p24_full = plan_kv_host_keep(q4_bf16_half, r24, 6144 * kMiB, 256, 180 * kMiB, 0, 0, 2);
        const auto [k16_both_p, k24_both_p] = resolve_pair({false, base16, p16_partial}, {false, base24, p24_partial});
        const auto [k16_one_p, k24_one_p] = resolve_pair({false, base16, p16_partial}, {true, base24, p24_full});
        const auto [k16_low, k24_low] = resolve_pair({true, base16, 24000}, {true, base24, 60000});
        const auto [k16_up, k24_up] = resolve_pair({true, base16, 48000}, {true, base24, 60000});

        // Case 7b: slots=256 configured, but budget_gb evicted 1 of 4 owned banks (3/4 full banks resident).
        const bool own_after_evict = own_layers_resident(4, [](int) { return true; }, [](int l) { return l < 3; });
        const int eff_slots_evicted = own_after_evict ? 256 : 0;
        const int p24_evicted = plan_kv_host_keep(q4_bf16, r24, 6144 * kMiB, eff_slots_evicted, 180 * kMiB);
        const int p24_configured256 = plan_kv_host_keep(q4_bf16, r24, 6144 * kMiB, 256, 180 * kMiB);
        const int k24_evicted = resolve_rank_kv_host_keep(
            {own_after_evict, base24, p24_configured256}, false, nullptr, [](int &) {});

        check(k16_both_p == 16384 && k24_both_p == 32768 &&
              k16_one_p == 16384 && k24_one_p == 32768 &&
              k16_low == 16384 && k24_low == 32768 &&
              k16_up == 48000 && k24_up == 48000 &&
              !kv_host_moves(81920, size_t(k24_both_p), 2) &&
              !own_after_evict && p24_evicted == 32768 && p24_configured256 > 32768 && k24_evicted == 32768,
              "partial or budget-evicted banks preserve each rank's local baseline (got 16G=" +
              std::to_string(k16_both_p) + ", 24G=" + std::to_string(k24_both_p) +
              ", one_partial_24G=" + std::to_string(k24_one_p) + ", evicted=" + std::to_string(k24_evicted) + ")");
    }

    // 8. BF16 --split layer with explicit slots=256 retains candidate keep (62,655) when fit_max_slots admission passes
    //    (4,758 MiB <= 5,120 MiB), instead of cutting to 38,031 via a full-model 10-layer replan.
    {
        MemShape q4_bf16 = q4;
        q4_bf16.kv_pos_bytes = 0;
        MemShape q4_bf16_half = q4_bf16;
        q4_bf16_half.attention_layers = 5;
        MemRun rs{};
        rs.context = 262144;
        rs.kv_host = true;
        rs.small_card = false;
        rs.sequences = 1;

        const size_t free_per_rank = 5120 * kMiB;
        const int cand = plan_kv_host_keep(q4_bf16_half, rs, free_per_rank, 256, 180 * kMiB, 0, 0, /*kv_cards=*/2);
        const int kept = bound_split_explicit_kv_keep(cand, q4_bf16, rs, free_per_rank, 256, /*split=*/true, /*slots_auto=*/false);
        MemRun rs_eff = rs;
        rs_eff.kv_host_keep = kept;
        const ContextKeep ck = context_keep(q4_bf16, rs_eff);

        // Tighter admission check: if a synthetic candidate (90,000) would exceed fit_max_slots at 5,120 MiB,
        // bound_split_explicit_kv_keep steps it down to the largest admissible value (> 62,655) without failing admission.
        const int capped_hi = bound_split_explicit_kv_keep(90000, q4_bf16, rs, free_per_rank, 256, true, false);
        MemRun rs_hi = rs;
        rs_hi.kv_host_keep = capped_hi;
        const ContextKeep ck_hi = context_keep(q4_bf16, rs_hi);

        check(cand == 62655 && kept == 62655 &&
              fit_max_slots(ck, free_per_rank, false, false, 256, 12000 * kMiB) == -1 &&
              !kv_host_moves(196608, size_t(kept), 2) &&
              capped_hi > 62655 && capped_hi < 90000 &&
              fit_max_slots(ck_hi, free_per_rank, false, false, 256, 12000 * kMiB) == -1,
              "BF16 --split layer explicit slots=256 retains candidate when fit_max_slots passes (cand=" +
              std::to_string(cand) + ", kept=" + std::to_string(kept) + ", capped_hi=" + std::to_string(capped_hi) + ")");
    }

    {
        using tqllm::KvBasis;
        using tqllm::KvCodecId;
        using tqllm::KvCodecs;
        const KvCodecs bf16{{KvCodecId::Bf16, KvBasis::Raw}, {KvCodecId::Bf16, KvBasis::Raw}};
        const KvCodecs raw_q8{{KvCodecId::RawQ8, KvBasis::Raw}, {KvCodecId::RawQ8, KvBasis::Raw}};
        const KvCodecs raw_q8q4{{KvCodecId::RawQ8, KvBasis::Raw}, {KvCodecId::RawQ4, KvBasis::Raw}};
        const KvCodecs rot_q8{{KvCodecId::RotQ8, KvBasis::Wht32}, {KvCodecId::RotQ8, KvBasis::Wht32}};
        const KvCodecs raw_q4{{KvCodecId::RawQ4, KvBasis::Raw}, {KvCodecId::RawQ4, KvBasis::Raw}};
        const KvCodecs tq3{{KvCodecId::Tq3, KvBasis::Wht32}, {KvCodecId::Tq3, KvBasis::Wht32}};
        const KvCodecs unknown{};
        check(fn_kv_codecs_supported(bf16) && fn_kv_codecs_supported(raw_q8) && fn_kv_codecs_supported(raw_q8q4),
              "fn_kv_rules: bf16, raw q8/q8, and raw q8/q4 are supported");
        check(!fn_kv_codecs_supported(rot_q8) && !fn_kv_codecs_supported(raw_q4) &&
              !fn_kv_codecs_supported(tq3) && !fn_kv_codecs_supported(unknown),
              "fn_kv_rules: rotated q8, raw q4, tq3, and unknown codecs are refused");
        check(fn_kv_mongrel_ok(bf16) && !fn_kv_mongrel_ok(raw_q8) && !fn_kv_mongrel_ok(raw_q8q4) &&
              !fn_kv_mongrel_ok(rot_q8) && !fn_kv_mongrel_ok(unknown),
              "fn_kv_rules: MongrelKV accepts BF16 only");
        check(fn_kv_state_io_ok(bf16) && fn_kv_state_io_ok(raw_q8) && fn_kv_state_io_ok(raw_q8q4) &&
              !fn_kv_state_io_ok(rot_q8) && !fn_kv_state_io_ok(tq3) && !fn_kv_state_io_ok(unknown),
              "fn_kv_rules: state IO matches supported codecs");
        check(fn_kv_reject_reason("bf16", true, bf16).empty() &&
              fn_kv_reject_reason("qsa-q8", true, raw_q8).empty() &&
              fn_kv_reject_reason("qsa-q8q4", true, raw_q8q4).empty(),
              "fn_kv_rules: supported formats return empty reject reason");
        check(fn_kv_reject_reason("toy-nosel", false, bf16).find("toy-nosel") != std::string::npos &&
              fn_kv_reject_reason("toy-small", true, unknown).find("toy-small") != std::string::npos &&
              fn_kv_reject_reason("toy-rot-q8", true, rot_q8).find("rot-q8/wht32") != std::string::npos,
              "fn_kv_rules: reject reason names the format and codec/basis");
        check(fn_kv_state_layout_tag("bf16", bf16) == "bf16" &&
              fn_kv_state_layout_tag("qsa-q8", raw_q8) == "qsa-q8:raw-q8/raw+raw-q8/raw" &&
              fn_kv_state_layout_tag("qsa-q8q4", raw_q8q4) == "qsa-q8q4:raw-q8/raw+raw-q4/raw" &&
              fn_kv_state_layout_tag("q8/q8", rot_q8) != fn_kv_state_layout_tag("qsa-q8", raw_q8),
              "fn_kv_rules: state layout tags keep bf16 compatible and distinguish raw vs rotated");
        check(fn_kv_option_name("", "", "", "bf16").empty() &&
              fn_kv_option_name("tq3", "q8_0", "q8_0", "q8/q8") == "tq3" &&
              fn_kv_option_name("", "q8_0", "q4_0", "q8/q4") == "q8/q4",
              "fn_kv_rules: option name selection gives --kv priority and passes -ctk/-ctv through");
    }

    return failures;
}
