// Flash-Next start-up memory plan (memory_plan.hpp, no CUDA): pinned to the numbers of real starts.
#include "models/qwen/qwen4exp/memory_plan.hpp"
#include "formats/kv/qsa_gather_state.hpp"
#include "core/prefill_windows.hpp"
#include "core/prompt_change.hpp"
#include <cctype>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>
#include <vector>
#include <string>

using namespace tqllm::flashnext;
static int failures = 0;
static void check(bool ok, const std::string & what) { if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++failures; } }
static size_t mb(double x) { return size_t(x * double(kMiB)); }

int main() {
    {   // #241 round 3 (RTX 5060 Ti 16 GB, --np 1, prompt cache on, the reporter's growing conversation): resumed turns
        // were refused while cache off read the same prompts. Measured at the 91760-token turn resuming 49152 kept rows:
        // the plan needs 11015 MB (trunk peak 9566), the sequence holds 924 MB of K/V on the device and 11 layers' indexer
        // keys (198 MB), 40 banks of 212.75 MB give 9740 MB free, and the last turn's host K/V gathers hold 488 MB. Before,
        // only the K/V was credited and nothing more was freed: "10091 MB needed, 9740 MB free"; with the indexer keys
        // credited it is still 152 MB short until the plan's make_room releases the gathers (a speed path).
        const size_t MB = size_t(1) << 20, need = 11015 * MB, peak = 9566 * MB, kv = 924 * MB, idx = 198 * MB, gathers = 488 * MB;
        const size_t bank = 8510 * MB / 40;
        const int banks = 40;
        auto fits = [&](size_t credit, bool release_gathers) {
            size_t free_b = 9740 * MB - size_t(banks) * bank;
            std::set<int> resident; for (int l = 0; l < banks; ++l) resident.insert(l);
            tqllm::BankLedger::Ops ops;
            ops.lru_layers = [&] { return std::vector<int>(resident.begin(), resident.end()); };
            ops.bank_bytes = [&](int) { return bank; };
            ops.release = [&](int l) { resident.erase(l); free_b += bank; };
            ops.refill = [&](int l) { resident.insert(l); free_b -= bank; return true; };
            ops.free_bytes = [&] { return free_b; };
            bool held = release_gathers;
            ops.make_room = [&](size_t) { if (held) { free_b += gathers; held = false; } };
            tqllm::BankLedger ledger(std::move(ops));
            tqllm::PrefillPlan p; p.need = need - credit; p.release = p.need > free_b ? p.need - free_b : 0;
            try { tqllm::borrow_banks(ledger, p, tqllm::BorrowMode::Auto); return true; } catch (const std::exception &) { return false; }
        };
        const size_t old_credit = std::min(resident_kv_in_plan(kv, need, peak), need), new_credit = plan_resident_bytes(kv, idx, need, peak);
        check(old_credit == 924 * MB && new_credit == 1122 * MB, "#241 round 3: the plan credits the kept indexer keys beside the K/V (1122 MB)");
        check(!fits(old_credit, false), "#241 round 3: the old plan refuses the 91.8K resumed turn (as measured)");
        check(!fits(new_credit, false), "#241 round 3: the indexer credit alone leaves it 152 MB short (as measured)");
        check(fits(new_credit, true), "#241 round 3: releasing the gathers in make_room fits it");
        check(plan_resident_bytes(kv, idx, 1000 * MB, 0) == 1000 * MB, "the credit never exceeds the need");
        check(start_releases_decode_buffers(49152, 1) && start_releases_decode_buffers(0, 1) && !start_releases_decode_buffers(49152, 4),
              "one sequence's start, new or resumed, returns what the last decode grew; several keep it");
    }
    {   // #241 round 3: a kept buffer of a 131072-row capacity (one of 22: 1024 bytes a row, 2 MB pages) with 45402 rows
        // written, its oldest 12 pages moved to host memory by kv_to_host, and every unwritten page on the host (mapped when
        // first written): only the written host pages come back before the prefill, not the unwritten capacity
        const size_t pg = size_t(2) << 20, cap = 131072, row = 1024;
        std::vector<uint8_t> on_host(cap * row / pg, 1);
        const size_t written = 45402, wp = (written * row + pg - 1) / pg;
        for (size_t i = 12; i < wp; ++i) on_host[i] = 0;
        size_t all = 0; for (auto h : on_host) if (h) all += pg;
        check(kv_written_host_bytes(on_host, pg, cap * row, cap, written) == 12 * pg,
              "#241 round 3: K/V to bring back = the written host pages (24 MB), not every host page (" + std::to_string(all >> 20) + " MB)");
        check(kv_written_host_bytes(on_host, pg, cap * row, cap, 0) == 0, "nothing written: nothing to bring back");
    }
    {   // #260: MXFP8 prefill buffers are sized and admitted by the computed memory plan (Full -> Compact -> Off),
        // replacing the fixed card-size cutoff cliff while preserving TQFN_PREFILL_MXFP8 and --exact strict overrides.
        Fp8PrefillConfig elig; elig.supported = true; elig.tokens = 256;
        check(fp8_prefill_env_override(nullptr) == -1 && fp8_prefill_env_override("") == -1 &&
              fp8_prefill_env_override("0") == 0 && fp8_prefill_env_override("off") == 0 &&
              fp8_prefill_env_override("1") == 1 && fp8_prefill_env_override("on") == 1,
              "fp8_prefill_env_override preserves auto (-1) / off (0) / on (1) semantics");
        elig.exact = true; elig.env_override = 1;
        check(!fp8_prefill_eligible(elig), "#517: --exact on (and strict) reads prompts in FP16, even with TQFN_PREFILL_MXFP8=1");
        elig.exact = false;
        check(fp8_prefill_eligible(elig), "#517: --exact off keeps MXFP8 prompt reading");
        check(!head_fp8_fits(true, size_t(64) << 30, 4096, 2048, 64 * kMiB, 0) &&
              head_fp8_fits(false, size_t(64) << 30, 4096, 2048, 64 * kMiB, 0),
              "#517: the MXFP8 LM head follows the same rule (FP16 with --exact on)");

        // Qwen4-35B-A3B geometry (hidden=2048, widest dense quantized matrix ssm_out=4096, max weights=12 MiB elems):
        Fp8PrefillConfig cfg;
        cfg.supported = true;
        cfg.tokens = 16384;
        cfg.dense_min = 256;
        cfg.sub = 2048;
        cfg.hidden = 2048;
        cfg.max_x_cols = 4096;
        cfg.max_w_elems = 12 * kMiB;

        const Fp8PrefillPlan p_full = select_fp8_prefill_plan(cfg, mb(2000));
        Fp8PrefillConfig cfg_hidden = cfg; cfg_hidden.max_x_cols = 0;
        const Fp8PrefillPlan p_hidden = select_fp8_prefill_plan(cfg_hidden, mb(2000));
        check(p_full.mode == Fp8PrefillMode::Full && p_full.ws_bytes == 64 * kMiB && p_full.res_budget == 0 &&
              p_full.peak_bytes > p_hidden.peak_bytes && p_full.peak_bytes > mb(180) && p_full.peak_bytes < mb(205),
              "#260: 2 GB prefill headroom admits Full MXFP8 buffers (~188 MiB peak at 16K x 4096)");

        // Tight headroom (e.g. 150 MiB): Full (~188 MiB) does not fit, Compact (~136 MiB with 32 MiB ws) fits!
        const Fp8PrefillPlan p_compact = select_fp8_prefill_plan(cfg, mb(150));
        check(p_compact.mode == Fp8PrefillMode::Compact && p_compact.ws_bytes == 32 * kMiB &&
              p_compact.peak_bytes <= mb(150) && p_compact.peak_bytes < p_full.peak_bytes,
              "#260: tight 150 MiB headroom steps down to Compact MXFP8 buffers (32 MiB ws)");

        // Very tight headroom (e.g. 50 MiB): disables cleanly without borrowing or OOM!
        const Fp8PrefillPlan p_off = select_fp8_prefill_plan(cfg, mb(50));
        check(p_off.mode == Fp8PrefillMode::Off && p_off.peak_bytes == 0 && p_off.add_bytes == 0,
              "#260: 50 MiB headroom disables MXFP8 buffers cleanly");

        // Overrides: TQFN_PREFILL_MXFP8=0 disables even with huge headroom; =1 forces Compact even when tight;
        // --exact on/strict always disables even with TQFN_PREFILL_MXFP8=1 (#517); tokens < dense_min disables.
        Fp8PrefillConfig cfg_off = cfg; cfg_off.env_override = 0;
        Fp8PrefillConfig cfg_on = cfg; cfg_on.env_override = 1;
        Fp8PrefillConfig cfg_strict = cfg_on; cfg_strict.exact = true;
        Fp8PrefillConfig cfg_short = cfg; cfg_short.tokens = 128;
        check(select_fp8_prefill_plan(cfg_off, mb(20000)).mode == Fp8PrefillMode::Off &&
              select_fp8_prefill_plan(cfg_on, mb(50)).mode == Fp8PrefillMode::Compact &&
              select_fp8_prefill_plan(cfg_strict, mb(20000)).mode == Fp8PrefillMode::Off &&
              select_fp8_prefill_plan(cfg_short, mb(20000)).mode == Fp8PrefillMode::Off,
              "#260: honors TQFN_PREFILL_MXFP8=0/1, --exact on/strict (#517), and dense_min");

        // Huge headroom (>= 12 GiB, e.g. GB10 / 48-96 GB cards) enables persistent weight caching; already-resident
        // fp8_now deducts existing allocation from add_bytes.
        const Fp8PrefillPlan p_big = select_fp8_prefill_plan(cfg, size_t(16) << 30);
        check(p_big.mode == Fp8PrefillMode::Full && p_big.res_budget == (size_t(4) << 30),
              "#260: >=12 GiB headroom enables persistent MXFP8 weight cache without card-size switch");
        Fp8PrefillConfig cfg_reuse = cfg; cfg_reuse.fp8_now = p_full.peak_bytes;
        check(select_fp8_prefill_plan(cfg_reuse, mb(16)).mode == Fp8PrefillMode::Full &&
              select_fp8_prefill_plan(cfg_reuse, mb(16)).add_bytes == 0,
              "#260: already-allocated fp8_now is deducted so warm buffers need 0 additional headroom");

        // End-to-end 16 GB RTX 5060 Ti prefill admission scenarios via admit_fp8_prefill:
        // (1) 92K multi-chunk cache-off prefill borrowing all 40 banks (~11.3 GiB room, ~9.5 GiB plan): admits Full MXFP8!
        {
            tqllm::PrefillPlan plan, ledger;
            plan.trunk_peak = mb(9500); plan.catchup_peak = mb(6900); plan.need = mb(9500);
            ledger = plan;
            Fp8AdmitInput ain;
            ain.borrow_all = true; ain.small_card = true;
            ain.free_now = mb(690); ain.mtp_live = mb(104); ain.banks_total = mb(10590);
            ain.cfg = cfg; ain.cfg.tokens = 28672;
            const size_t ctx_before = plan.need - std::max(plan.trunk_peak, plan.catchup_peak);
            const Fp8PrefillPlan admitted = admit_fp8_prefill(ain, plan, ledger);
            check(admitted.mode == Fp8PrefillMode::Full &&
                  plan.trunk_peak == mb(9500) + admitted.add_bytes &&
                  plan.chunk.fp8_gemm == admitted.add_bytes &&
                  ledger.need == mb(9500) + admitted.add_bytes &&
                  plan.need - std::max(plan.trunk_peak, plan.catchup_peak) == ctx_before,
                  "#260: 16 GB 92K prefill with borrowed banks admits Full MXFP8 and preserves ctx term");
        }
        // (2) Tight 119K prompt on 16 GB card (only ~40 MiB headroom): disables MXFP8 cleanly without exceeding room!
        {
            tqllm::PrefillPlan plan, ledger;
            plan.trunk_peak = mb(9500); plan.catchup_peak = mb(6900); plan.need = mb(11344);
            ledger = plan;
            Fp8AdmitInput ain;
            ain.borrow_all = true; ain.small_card = true;
            ain.free_now = mb(690); ain.mtp_live = mb(104); ain.banks_total = mb(10590);
            ain.cfg = cfg; ain.cfg.tokens = 28672;
            const Fp8PrefillPlan admitted = admit_fp8_prefill(ain, plan, ledger);
            check(admitted.mode == Fp8PrefillMode::Off && plan.need == mb(11344) && ledger.need == mb(11344),
                  "#260: tight 16 GB 119K prompt (40 MiB spare) disables MXFP8 so the prompt still fits");
        }
        // (3) Resident no-borrow short prompt (4K tokens, ~90 MiB free above p_sized.need, ~85 MiB compact fits!):
        // Compact fits without borrowing (release stays 0), while Full (~154 MiB) would exceed free_now and stay off.
        {
            tqllm::PrefillPlan plan, ledger;
            plan.trunk_peak = mb(500); plan.catchup_peak = mb(200); plan.need = mb(600); plan.release = 0;
            ledger = plan;
            Fp8AdmitInput ain;
            ain.stay_resident = true; ain.small_card = true; ain.free_now = mb(690);
            ain.cfg = cfg; ain.cfg.tokens = 4096;
            const Fp8PrefillPlan admitted = admit_fp8_prefill(ain, plan, ledger);
            check(admitted.mode == Fp8PrefillMode::Compact && plan.release == 0 && ledger.release == 0,
                  "#260: 16 GB 4K resident prompt admits Compact MXFP8 without triggering bank borrows");
        }
        // (4) picked_no_borrow=true with clear_mtp_for_resident (mtp_live > 0): plan_add exceeds free_now alone
        //     but fits inside free_now + mtp_live, so neither plan nor ledger requests bank borrows.
        {
            tqllm::PrefillPlan plan, ledger;
            plan.trunk_peak = mb(500); plan.catchup_peak = mb(200); plan.need = mb(640); plan.release = 0;
            ledger = plan;
            Fp8AdmitInput ain;
            ain.picked_no_borrow = true; ain.stay_resident = true; ain.small_card = true;
            ain.free_now = mb(690); ain.mtp_live = mb(104); ain.no_borrow_headroom = mb(8);
            ain.cfg = cfg; ain.cfg.tokens = 4096;
            const Fp8PrefillPlan admitted = admit_fp8_prefill(ain, plan, ledger);
            check(admitted.mode == Fp8PrefillMode::Compact &&
                  ledger.need > ain.free_now && ledger.need <= ain.free_now + ain.mtp_live &&
                  plan.release == 0 && ledger.release == 0,
                  "#260: picked_no_borrow with mtp_live>0 keeps release==0 when plan+fp8 fits free_now + mtp_live");
        }
        // Release policy & head FP8 check (no card-size switch):
        check(should_release_fp8_prefill(false, 0, mb(10000), mb(2048)) &&
              !should_release_fp8_prefill(true, 0, mb(10000), mb(2048)) &&
              !should_release_fp8_prefill(false, mb(500), mb(4000), mb(2048)) &&
              should_release_fp8_prefill(false, mb(500), mb(1000), mb(2048)),
              "#260: release policy releases transient FP8 buffers after prefill and keeps warm buffers above keep_bytes");
        check(!head_fp8_fits(false, mb(2200), 248320, 2048, 64 * kMiB, mb(512), 256) &&
              head_fp8_fits(false, mb(2500), 248320, 2048, 64 * kMiB, mb(512), 256) &&
              !head_fp8_fits(true, mb(2500), 248320, 2048, 64 * kMiB, mb(512), 256),
              "#260: head_fp8_fits checks full head + init + fp8_tmp + logits + keep without small_card switch");
        // #260 review Finding 4: head_fp8_reuse_fits re-checks VRAM when expanding shortlist -> full head or after fp8_tmp_ was freed.
        check(!head_fp8_reuse_fits(false, mb(800), 248320, 2048, 256, mb(512), false, 0, mb(16), mb(4), mb(1), mb(1), 0, 0, true) &&
              head_fp8_reuse_fits(false, mb(2300), 248320, 2048, 256, mb(512), false, 0, mb(16), mb(4), mb(1), mb(1), 0, 0, true) &&
              head_fp8_reuse_fits(false, mb(600), 248320, 2048, 256, mb(512), true, 0, mb(16), mb(4), mb(1), mb(1), 0, mb(250), true) &&
              !head_fp8_reuse_fits(false, mb(1550), 248320, 2048, 256, mb(512), false, 0, mb(16), mb(4), mb(1), mb(1), 0, 0, false) &&
              head_fp8_reuse_fits(false, mb(2050), 248320, 2048, 256, mb(512), false, 0, mb(16), mb(4), mb(1), mb(1), 0, 0, false),
              "#260 review 4: head_fp8_reuse_fits enforces free VRAM for shortlist->full expansion and freed fp8_tmp_");

        // Joint chunk + FP8 selection: when plain chunk 28672 leaves only ~100 MiB (92K on 16 GB),
        // prefill_choice_with_fp8 steps down 1/8 to 24576 so Full MXFP8 fits, while staying at 16384 Off if ultra-tight.
        tqllm::PrefillShape sh35;
        sh35.hidden = 2048; sh35.hc = 4; sh35.expert_ff = 512; sh35.topk = 8; sh35.experts = 256; sh35.layers = 40;
        const auto tune_mock = [&](int ch, int bl) {
            tqllm::PrefillTuning tn;
            tn.chunk = ch; tn.sub = std::min(2048, bl); tn.stage = 192;
            tn.arena_bytes = size_t(ch) * 160 * 1024;
            tn.context_bytes = mb(2000);
            tn.workspace_bytes = mb(1024);
            return tn;
        };
        const size_t need_28k = tqllm::prefill_plan(sh35, tune_mock(28672, 1024), 92253, 0).need;
        const size_t room_28k = need_28k + mb(80) - mb(104);  // fits 28672 plain (+80 MiB spare), excludes 32768 and Full FP8
        const auto c_plain = tqllm::prefill_choice(sh35, tune_mock, 92253, room_28k, mb(104), 0, 32768, 1024, 2048);
        const auto c_joint = prefill_choice_with_fp8(sh35, tune_mock, cfg, 92253, room_28k, mb(104), 0, 32768, 1024, 2048);
        const auto c_explicit = prefill_choice_with_fp8(sh35, tune_mock, cfg, 92253, room_28k, mb(104), 0, 28672, 1024, 2048, true, false);
        const auto c_step = prefill_choice_with_fp8(sh35, tune_mock, cfg, 92253, room_28k, mb(104), 0, 28672, 1024, 2048, false, true);
        check(c_plain.chunk == 28672 && c_joint.chunk == 24576 && c_joint.need <= room_28k + mb(104) &&
              c_explicit.chunk == 28672 && c_step.chunk == 24576,
              "#260: prefill_choice_with_fp8 steps 28672->24576 when chunk_set=false/step_first=true and keeps explicit chunk_set=true");
        // Ultra-tight room: cannot fit Compact FP8 within min_chunk floor -> falls back to plain chunk cleanly.
        const size_t min_need = tqllm::prefill_plan(sh35, tune_mock(16384, 512), 92253, 0).need;
        const auto c_tight = prefill_choice_with_fp8(sh35, tune_mock, cfg, 92253, min_need + mb(20), 0, 0, 16384, 512, 16384);
        check(c_tight.chunk == 16384, "#260: prefill_choice_with_fp8 falls back to plain chunk when FP8 does not fit");

        // Forced TQFN_PREFILL_MXFP8=1 on a tight chunk must charge honestly (not clamp below init_bytes / add_bytes).
        {
            tqllm::PrefillPlan plan, ledger;
            plan.trunk_peak = mb(9500); plan.catchup_peak = mb(6900); plan.need = mb(11244);
            ledger = plan;
            Fp8AdmitInput ain;
            ain.borrow_all = true; ain.small_card = true;
            ain.free_now = mb(690); ain.mtp_live = mb(104); ain.banks_total = mb(10590);
            ain.cfg = cfg_on; ain.cfg.tokens = 28672;
            const Fp8PrefillPlan admitted = admit_fp8_prefill(ain, plan, ledger);
            check(admitted.mode == Fp8PrefillMode::Compact &&
                  ledger.need == mb(11244) + admitted.add_bytes &&
                  admitted.add_bytes >= admitted.init_bytes,
                  "#260 review: TQFN_PREFILL_MXFP8=1 charges full add_bytes honestly instead of clamping below init_bytes");
        }
        // #260 review Finding 1a: res_budget must never be sized from unborrowed banks_total when borrowing banks.
        {
            tqllm::PrefillPlan plan, ledger;
            plan.trunk_peak = mb(3500); plan.catchup_peak = mb(2000); plan.need = mb(4096);
            ledger = plan;
            Fp8AdmitInput ain;
            ain.free_now = mb(1024); ain.banks_total = mb(16384);
            ain.cfg = cfg;
            const Fp8PrefillPlan admitted = admit_fp8_prefill(ain, plan, ledger);
            check(admitted.mode == Fp8PrefillMode::Full && admitted.res_budget == 0,
                  "#260 review 1a: borrowing banks must not grant unbudgeted res_budget out of unborrowed banks_total");
        }
        // #260 review Finding 1c: borrow_spare_bytes (384 MiB on non-small_card) must be included when FP8 flips release 0 -> >0.
        {
            tqllm::PrefillPlan plan, ledger;
            plan.trunk_peak = mb(4000); plan.catchup_peak = mb(2000); plan.need = mb(4950); plan.release = 0;
            ledger = plan;
            Fp8AdmitInput ain;
            ain.free_now = mb(5000); ain.banks_total = mb(300);  // 350 MiB raw headroom, but 0-> >0 release needs 384 MiB spare!
            ain.cfg = cfg;
            const Fp8PrefillPlan admitted = admit_fp8_prefill(ain, plan, ledger);
            check(admitted.mode == Fp8PrefillMode::Off && ledger.need == mb(4950) && ledger.release == 0,
                  "#260 review 1c: 0 -> >0 release flip accounts for 384 MiB borrow spare before admitting FP8");
        }
        // #260 review Finding 1a (unborrowed res_budget stability): granted only from unborrowed headroom above kept banks,
        // and fp8_res_now prevents steady-state thrashing across consecutive requests.
        {
            tqllm::PrefillPlan base_p, plan, ledger;
            base_p.trunk_peak = mb(3000); base_p.catchup_peak = mb(1500); base_p.need = mb(4096); base_p.release = 0;
            plan = base_p; ledger = base_p;
            Fp8AdmitInput ain;
            ain.stay_resident = true; ain.free_now = mb(20000); ain.banks_total = mb(10000);
            ain.cfg = cfg;
            const Fp8PrefillPlan a1 = admit_fp8_prefill(ain, plan, ledger);
            check(a1.mode == Fp8PrefillMode::Full && a1.res_budget > mb(3000) && a1.res_budget <= (size_t(4) << 30),
                  "#260 review 1a: unborrowed >=12 GiB headroom grants res_budget without borrowing banks");
            // Next request has free_now reduced by retained res_now == a1.res_budget: res_budget must stay equal!
            tqllm::PrefillPlan p2 = base_p, l2 = base_p;
            Fp8AdmitInput ain2 = ain;
            ain2.free_now = ain.free_now - a1.res_budget;
            ain2.cfg.fp8_res_now = a1.res_budget;
            const Fp8PrefillPlan a2 = admit_fp8_prefill(ain2, p2, l2);
            check(a2.res_budget == a1.res_budget && a2.add_bytes == a1.add_bytes,
                  "#260 review 1a+2: retained fp8_res_now neither collapses add_bytes nor thrashes res_budget");
        }
        // #260 review Finding 1b: split rank whose all_experts_resident omitted staging (staging == 0) must restore
        // staging_if_borrow when borrowing banks, and stay Off if staging + FP8 + spare does not fit avail.
        {
            tqllm::PrefillPlan plan, ledger;
            plan.trunk_peak = mb(3000); plan.catchup_peak = mb(1500); plan.need = mb(4000); plan.release = 0;
            plan.chunk.staging = 0;
            ledger = plan;
            Fp8AdmitInput ain;
            ain.stay_resident = false; ain.free_now = mb(4050); ain.banks_total = mb(1000);
            ain.staging_if_borrow = mb(500);
            ain.cfg = cfg;
            // Raw headroom is 1000+50=1050 MiB, enough for Full (~188) + spare (384), AND + staging (500) = 1072 > 1050!
            // Compact (~136) + staging (500) + spare (384) = 1020 <= 1050 -> admits Compact and restores 500 MiB staging!
            const Fp8PrefillPlan admitted = admit_fp8_prefill(ain, plan, ledger);
            check(admitted.mode == Fp8PrefillMode::Compact &&
                  plan.chunk.staging == mb(500) &&
                  ledger.need == mb(4000) + admitted.add_bytes + mb(500) &&
                  ledger.release > 0,
                  "#260 review 1b: split all_experts_resident restores staging_if_borrow when borrowing banks");
        }
        // #260 review Finding 1c: mtp_will_clear + mtp_live ordering helper.
        {
            check(!fp8_mtp_clears_before_admit(false, true, true, mb(100), true),
                  "#260 review 1c: single-chunk prompt (T <= chunk) never clears MTP or counts mtp_live");
            tqllm::PrefillPlan plan, ledger;
            plan.need = mb(5000); plan.release = 0; ledger = plan; ledger.need = mb(5150); ledger.release = mb(150);
            const auto settled = fp8_settle_mtp_clear(true, false, false, true, mb(500), mb(5000), plan, ledger);
            check(settled.mtp_will_clear && ledger.release == 0 && plan.release == 0,
                  "#260 review 1c: 0 -> >0 release flip on T>chunk clears MTP and settles release against mtp_live");
        }
        // #260 review Finding 3: output_hc_down.weight (max_x_cols=8192) and inline MTP eh_proj (m * hc x 2*h) sizing.
        {
            Fp8PrefillConfig cfg_hc = cfg;
            cfg_hc.tokens = 2048; cfg_hc.sub = 2048; cfg_hc.hidden = 2048;
            cfg_hc.max_x_cols = 8192;  // output_hc_down.weight (2048 * 4 = 8192)
            cfg_hc.hc = 4; cfg_hc.mtp_eh_cols = 4096;  // eh_proj: 2048*4 = 8192 rows x 4096 cols = 32 MiB
            const Fp8PrefillPlan p_with_eh = size_fp8_prefill_mode(cfg_hc, Fp8PrefillMode::Compact, 0);
            Fp8PrefillConfig cfg_no_eh = cfg_hc; cfg_no_eh.hc = 0; cfg_no_eh.mtp_eh_cols = 0;
            const Fp8PrefillPlan p_no_eh = size_fp8_prefill_mode(cfg_no_eh, Fp8PrefillMode::Compact, 0);
            check(p_with_eh.peak_bytes >= p_no_eh.peak_bytes + mb(16),
                  "#260 review 3: inline MTP eh_proj row expansion (8192x4096=32 MiB vs 2048x8192=16 MiB) is budgeted");
            Fp8PrefillConfig cfg_4k = cfg_hc; cfg_4k.max_x_cols = 4096; cfg_4k.tokens = 16384;
            Fp8PrefillConfig cfg_8k = cfg_4k; cfg_8k.max_x_cols = 8192;
            check(size_fp8_prefill_mode(cfg_8k, Fp8PrefillMode::Full, 0).peak_bytes >
                  size_fp8_prefill_mode(cfg_4k, Fp8PrefillMode::Full, 0).peak_bytes,
                  "#260 review 3: output_hc_down max_x_cols=8192 increases Full peak over 4096");
        }
        // #260 follow-up Edge 1: pre-borrow never shrinks Full -> Compact scratch or trims when !fp8_;
        // post-borrow shrink updates ledger_plan.need via fp8_shrink_need_delta so borrow_banks and kv_to_device stay exact.
        {
            check(fp8_pre_borrow_action(Fp8PrefillMode::Compact, false, false, false, 0, 0) == Fp8PreBorrowAction::None &&
                  fp8_pre_borrow_action(Fp8PrefillMode::Full, false, false, false, 0, 0) == Fp8PreBorrowAction::None &&
                  fp8_pre_borrow_action(Fp8PrefillMode::Compact, true, false, false, 0, 0) == Fp8PreBorrowAction::None &&
                  fp8_pre_borrow_action(Fp8PrefillMode::Compact, true, false, false, mb(500), 0) == Fp8PreBorrowAction::EvictResOnly &&
                  fp8_pre_borrow_action(Fp8PrefillMode::Off, false, false, false, 0, 0) == Fp8PreBorrowAction::None &&
                  fp8_pre_borrow_action(Fp8PrefillMode::Off, true, false, false, 0, 0) == Fp8PreBorrowAction::ReleasePrefill &&
                  fp8_pre_borrow_action(Fp8PrefillMode::Off, false, true, false, 0, 0) == Fp8PreBorrowAction::ReleasePrefill &&
                  fp8_pre_borrow_action(Fp8PrefillMode::Off, true, true, true, 0, 0) == Fp8PreBorrowAction::None,
                  "#260 follow-up 1: pre-borrow never shrinks scratch or trims when !fp8_, and keeps head_fp8_-only on Off");

            Fp8PrefillConfig cfg_fc = cfg;
            cfg_fc.tokens = 24576;
            const Fp8PrefillPlan full_m = size_fp8_prefill_mode(cfg_fc, Fp8PrefillMode::Full, 0);
            const Fp8PrefillPlan comp_m = size_fp8_prefill_mode(cfg_fc, Fp8PrefillMode::Compact, 0);
            const size_t full_scr = full_m.init_bytes, comp_scr = comp_m.init_bytes;
            const size_t freed_scr = full_scr - comp_scr;
            check(comp_m.peak_bytes > full_scr && full_scr > comp_scr && freed_scr > mb(50),
                  "#260 follow-up 1 setup: Full -> Compact shrinks >50 MiB while Compact peak exceeds Full scratch");
            cfg_fc.fp8_now = full_scr;

            // (a) Non-small-card borrow_banks spare check: shrinking before borrow_banks double-counts freed_scr and
            //     borrows fewer banks, leaving post-growth free VRAM below the 384 MiB spare; post-borrow shrink keeps it.
            auto run_borrow = [&](bool shrink_before_borrow) {
                tqllm::PrefillPlan plan, ledger;
                plan.trunk_peak = mb(900); plan.catchup_peak = mb(500); plan.need = mb(1000); plan.release = 0;
                ledger = plan;
                Fp8AdmitInput ain;
                ain.free_now = mb(980); ain.banks_total = mb(480); ain.cfg = cfg_fc;
                const Fp8PrefillPlan ad = admit_fp8_prefill(ain, plan, ledger);
                check(ad.mode == Fp8PrefillMode::Compact, "#260 follow-up 1a: admits Compact with retained Full scratch");
                size_t free_b = ain.free_now + (shrink_before_borrow ? freed_scr : 0);
                std::set<int> res; for (int l = 0; l < 8; ++l) res.insert(l);
                tqllm::BankLedger::Ops ops;
                ops.lru_layers = [&] { return std::vector<int>(res.begin(), res.end()); };
                ops.bank_bytes = [&](int) { return mb(60); };
                ops.release = [&](int l) { res.erase(l); free_b += mb(60); };
                ops.refill = [&](int) { return true; };
                ops.free_bytes = [&] { return free_b; };
                tqllm::BankLedger bl(std::move(ops));
                const size_t spare = tqllm::borrow_spare_bytes(ledger, false);
                tqllm::borrow_banks(bl, ledger, tqllm::BorrowMode::Auto, 0, {}, spare);
                if (!shrink_before_borrow) {
                    free_b += freed_scr;
                    ledger.need = tqllm::prefill_add_sat(ledger.need, fp8_shrink_need_delta(ad.peak_bytes, full_scr, comp_scr));
                }
                return std::tuple<size_t, size_t, size_t, size_t>{free_b, mb(1000) + (ad.peak_bytes - comp_scr), spare, ledger.need};
            };
            const auto [free_bug, peak_bug, spare_bug, need_bug] = run_borrow(true);
            const auto [free_fix, peak_fix, spare_fix, need_fix] = run_borrow(false);
            check(free_bug < peak_bug + spare_bug && free_fix >= peak_fix + spare_fix &&
                  need_fix == peak_fix && need_bug < peak_bug &&
                  kv_to_device_keep_free(need_fix, mb(100), mb(256)) == peak_fix - mb(100),
                  "#260 follow-up 1a: post-borrow shrink + fp8_shrink_need_delta prevents borrow_banks/kv_to_device double-count");

            // (b) PlanShort / make_room OOM guard: when available banks cannot cover Full->Compact peak, pre-borrow shrink
            //     double-counts freed_scr and silently skips make_room / PlanShort, while post-borrow shrink catches it.
            auto catches_short = [&](bool shrink_before_borrow) {
                tqllm::PrefillPlan plan, ledger;
                plan.trunk_peak = mb(900); plan.catchup_peak = mb(500); plan.need = mb(1000); plan.release = 0;
                ledger = plan;
                Fp8AdmitInput ain;
                ain.small_card = true; ain.free_now = mb(980); ain.banks_total = mb(32);
                ain.cfg = cfg_fc; ain.cfg.env_override = 1;  // forced Compact despite short banks
                (void) admit_fp8_prefill(ain, plan, ledger);
                size_t free_b = ain.free_now + (shrink_before_borrow ? freed_scr : 0);
                std::set<int> res{0};
                tqllm::BankLedger::Ops ops;
                ops.lru_layers = [&] { return std::vector<int>(res.begin(), res.end()); };
                ops.bank_bytes = [&](int) { return mb(32); };
                ops.release = [&](int l) { res.erase(l); free_b += mb(32); };
                ops.refill = [&](int) { return true; };
                ops.free_bytes = [&] { return free_b; };
                tqllm::BankLedger bl(std::move(ops));
                try { tqllm::borrow_banks(bl, ledger, tqllm::BorrowMode::Auto, 0, {}, 0); return false; }
                catch (const tqllm::PlanShort &) { return true; }
            };
            check(!catches_short(true) && catches_short(false),
                  "#260 follow-up 1b: keeping Full scratch during borrow_banks catches OOM PlanShort instead of double-counting");
            check(fp8_shrink_need_delta(mb(180), mb(132), mb(60)) == mb(72) &&
                  fp8_shrink_need_delta(mb(100), mb(132), mb(60)) == mb(40) &&
                  fp8_shrink_need_delta(mb(50), mb(132), mb(60)) == 0 &&
                  fp8_shrink_need_delta(mb(180), mb(60), mb(60)) == 0,
                  "#260 follow-up 1: fp8_shrink_need_delta handles peak > before, before > peak > after, and no-op cases");
        }
        // #260 follow-up Edge 2: release_fp8_if_needed drops fp8_+fp8_tmp_ when resident_used==0 but retains cached
        // head_fp8_ while free_bytes >= keep_b, dropping head_fp8_ only when free_bytes < keep_b (and !keep_buffers).
        {
            check(should_release_fp8_prefill(false, 0, mb(4000), mb(1536)) &&
                  !should_release_head_fp8(false, mb(4000), mb(1536)) &&
                  !should_release_head_fp8(false, mb(1536), mb(1536)) &&
                  should_release_head_fp8(false, mb(1536) - 1, mb(1536)) &&
                  !should_release_head_fp8(true, mb(100), mb(1536)),
                  "#260 follow-up 2: head_fp8_ survives borrowed prefill when free >= keep_b and drops when free < keep_b");
        }
    }
    {   // #241 follow-up (RTX 5060 Ti 16 GB, --np 1, --prompt-cache on): after Hindsight traffic a 119K prompt that starts a
        // new conversation was refused "12122 MB needed, 12085 MB free after releasing 40 banks" (37 MB short). The slot
        // still held the last conversation's kept snapshot (recurrent, conv and PLE state: 63 MB on the V100's request-start
        // ledger, the same model), which the new conversation never reads and the plan's room, measured at start, does not
        // count. The request start drops the kept states it cannot read, and the same borrow fits when those bytes come
        // back as free device memory. Modeled with the bank ledger: 40 banks, the free memory of that failure. (V100: the
        // snapshot sat in stream-ordered pool chunks that stayed reserved after the drop, so there the free memory at the
        // borrow did not change; the 5060 Ti has not been measured with the drop.)
        const size_t MB = size_t(1) << 20, bank = 290 * MB, need = 12122 * MB, kept = 63 * MB;
        const int banks = 40;
        const size_t free_held = 12085 * MB - size_t(banks) * bank;  // banks resident, the old snapshot still on the device
        auto fits = [&](int reused, int grid_snap, int block_snap, bool grid_kept, bool block_kept) {
            const auto d = kept_states_unread(reused, grid_snap, block_snap);
            // what the failing request start held: the snapshot (grid / block states on top of it when kept)
            size_t free_b = free_held + (d.snapshot ? kept : 0) - (grid_kept && !d.grid ? kept : 0) - (block_kept && !d.block ? kept : 0);
            std::set<int> resident; for (int l = 0; l < banks; ++l) resident.insert(l);
            tqllm::BankLedger::Ops ops;
            ops.lru_layers = [&] { return std::vector<int>(resident.begin(), resident.end()); };
            ops.bank_bytes = [&](int) { return bank; };
            ops.release = [&](int l) { resident.erase(l); free_b += bank; };
            ops.refill = [&](int l) { resident.insert(l); free_b -= bank; return true; };
            ops.free_bytes = [&] { return free_b; };
            tqllm::BankLedger ledger(std::move(ops));
            tqllm::PrefillPlan p; p.need = need; p.release = need > free_b ? need - free_b : 0;
            try { tqllm::borrow_banks(ledger, p, tqllm::BorrowMode::Auto); return true; } catch (const std::exception &) { return false; }
        };
        check(fits(0, 0, 0, false, false), "#241 kept states: a new conversation's 119K prompt fits once the last one's snapshot is dropped");
        check(fits(0, 98304, 0, true, false), "#241 kept states: and its grid state (kept at 98304 after a 119K prompt)");
        check(fits(0, 0, 0, true, true), "#241 kept states: grid / block states left without a position go too");
        const auto follow = kept_states_unread(5000, 3072, 4096);
        check(!follow.snapshot && !follow.grid && !follow.block, "#241 kept states: a follow-up turn keeps what its restore reads");
        const auto edited = kept_states_unread(3500, 3072, 4096);
        check(!edited.snapshot && !edited.grid && edited.block, "#241 kept states: a resume below the block state drops only it");
    }
    // #241: a K/V page goes to the device while the buffer stays within the share the plan gave it, whatever the card has
    // free; a smaller share moves pages one at a time (no cliff), and SIZE_MAX (no plan share) keeps every page there.
    {
        using tqllm::flashnext::kv_page_on_device;
        const size_t pg = size_t(2) << 20, share = 50 * pg;
        size_t dev = 0; int on = 0;
        for (int i = 0; i < 64; ++i) if (kv_page_on_device(dev, pg, share)) { dev += pg; ++on; }
        check(on == 50, "kv placement: exactly the plan's share of pages on the device (16 GB card, ~600 MB free)");
        int prev = 64;
        for (size_t sh = 64 * pg; sh + pg > pg; sh -= pg) {
            size_t d = 0; int n = 0;
            for (int i = 0; i < 64; ++i) if (kv_page_on_device(d, pg, sh)) { d += pg; ++n; }
            check(prev - n <= 1, "kv placement: one page less share moves at most one page to the host (no cliff)");
            prev = n;
        }
        size_t d = 0; int all = 0;
        for (int i = 0; i < 64; ++i) if (kv_page_on_device(d, pg, SIZE_MAX)) { d += pg; ++all; }
        check(all == 64, "kv placement: no plan share -> every page on the device");
        check(!kv_page_on_device(0, pg, pg - 1), "kv placement: a share smaller than one page keeps nothing on the device");
        check(kv_device_rows(16384) == 2 * 16384 + size_t(kPrefillChunkMax), "kv device rows: decode window + the largest prefill chunk");
        check(kv_device_rows(16384, 1024) == 2 * 16384 + 1024, "kv device rows: a known chunk replaces the largest");
        check(qsa_gather_rows(kQsaGatherDecodeQueries) == 16 * 2051, "gather rows: sized for a 16-query decode verify block, not a 64-query prefill slice");
    }
    // #538 secondary bug (grow3 on RTX 5060 Ti 16 GB): make_host_gather used a hardcoded 1 GiB reserve and charged
    // the shared decode scratch on every trunk layer (~1120 MiB threshold). On ballast, free VRAM dropped
    // 1968 -> 1774 -> 1094 MiB after layer 3, locking layers 7..39 out (9/10 attention layers read host K/V over PCIe);
    // even clean dropped 1260 -> 1100 MiB and locked layers 27..39 out.
    {
        const size_t row_bytes = 2048;  // Qwen4-35B-A3B BF16 K+V: 1024 + 1024 bytes/row
        const int cache_rows = kQsaGatherCacheRows;
        const int decode_rows = qsa_gather_rows(kQsaGatherDecodeQueries);
        const int slice64_rows = qsa_gather_rows(64);
        const int max_cells = 126984;
        const size_t cache_bytes = row_bytes * size_t(cache_rows) + size_t(cache_rows) * 8;         // ~32.125 MiB (CK/CV + tag/claim)
        const size_t decode_bytes = row_bytes * size_t(decode_rows) + size_t(decode_rows) * 8;      // ~64.34 MiB (K/V + pos/list)
        const size_t slice64_bytes = row_bytes * size_t(slice64_rows) + size_t(slice64_rows) * 8;   // ~257.38 MiB (K/V + pos/list)
        const size_t map_bytes = size_t(max_cells) * 8;                                             // ~0.97 MiB (flags + map)
        const size_t sc_keep = qsa_gather_keep_bytes(true, false, 0, true, false);
        const size_t lc_keep = qsa_gather_keep_bytes(false, false, 0, true, false);
        const size_t um_keep = qsa_gather_keep_bytes(false, false, 0, true, true);
        const size_t volta_keep = qsa_gather_keep_bytes(true, false, 0, false, false);
        const size_t user_keep = qsa_gather_keep_bytes(true, true, 768, true, false);
        check(sc_keep == mb(512), "qsa gather keep: small card uses 512 MiB bank_tier_keep_bytes");
        check(lc_keep == mb(768), "qsa gather keep: non-small discrete card floors at 768 MiB (regrow_keep)");
        check(um_keep == mb(384), "qsa gather keep: unified memory keeps 384 MiB QSA prefill reserve");
        check(volta_keep == mb(512), "qsa gather keep: Volta small card uses 512 MiB reserve");
        check(user_keep == mb(768), "qsa gather keep: honors explicit --prefill-reserve-mb");
        check(qsa_gather_keep_bytes(false, true, 0, true, false) == mb(768),
              "qsa gather keep: explicit 0 reserve still floors non-small discrete card at 768 MiB");
        check(qsa_gather_keep_bytes(true, true, 0, true, false) == mb(512),
              "qsa gather keep: explicit 0 reserve still keeps bank tier reserve (512 MiB small card)");
        // Allocation sizing includes non-K/V metadata (tag/claim, pos/list, flags/map) and constructs at init_rows directly
        // so the first prefill gather (shared or MTP) does not double-count or retire decode rows.
        check(qsa_gather_alloc_bytes(row_bytes, cache_rows, decode_rows, false, 64, max_cells) == cache_bytes + slice64_bytes + map_bytes,
              "qsa gather alloc: first prefill gather (shared or MTP) counts cache + 64-query rows + metadata without decode double-count");
        check(qsa_gather_alloc_bytes(row_bytes, cache_rows, decode_rows, false, kQsaGatherDecodeQueries, max_cells) == cache_bytes + decode_bytes + map_bytes,
              "qsa gather alloc: first decode gather counts cache + decode rows + metadata");
        check(qsa_gather_alloc_bytes(row_bytes, cache_rows, decode_rows, true, 64, max_cells) == cache_bytes,
              "qsa gather alloc: subsequent shared trunk gathers count only cache + tag/claim");
        // Finding 1: shared_ready is true only when a trunk gather exists AND shared_rows() >= init_rows.
        check(qsa_gather_shared_ready(true, true, slice64_rows, decode_rows, 64) &&
              !qsa_gather_shared_ready(true, true, decode_rows, decode_rows, 64) &&
              !qsa_gather_shared_ready(true, false, slice64_rows, decode_rows, 64) &&
              !qsa_gather_shared_ready(false, true, slice64_rows, decode_rows, 64),
              "qsa gather shared_ready: requires shared trunk gather AND shared_rows() >= init_rows");
        // Finding 2 & 6: nb in [17, 31] uses max(16, nb); nb == 32..63 -> later 64-query slice is NOT ready; nb = 95 picks 48.
        const int slice48_rows = qsa_gather_rows(qsa_host_gather_max_slice(48));
        check(qsa_host_gather_max_slice(16) == kQsaGatherDecodeQueries &&
              qsa_host_gather_max_slice(17) == 17 &&
              qsa_host_gather_max_slice(24) == 24 &&
              qsa_host_gather_max_slice(31) == 31 &&
              qsa_host_gather_max_slice(48) == 48 &&
              qsa_host_gather_max_slice(64) == 64 &&
              qsa_host_gather_max_slice(95) == 48 &&
              qsa_host_gather_max_slice(96) == 64 &&
              !qsa_gather_shared_ready(true, true, decode_rows, decode_rows, qsa_host_gather_max_slice(17)) &&
              !qsa_gather_shared_ready(true, true, slice48_rows, decode_rows, qsa_host_gather_max_slice(2048)),
              "qsa gather slice: nb 17..31 and 32..63 size accurately and are not treated as ready for larger slices");
        // Reproduce grow3 ballast (np1_ballast_r1): 1968 -> 1774 at layer 3 -> 1094 at layer 7.
        {
            size_t free_b = mb(1774);
            int made = 0;
            // Layer 3: first shared gather in prefill chunk 1 (slice_queries = 64).
            const bool l3 = qsa_gather_fits(free_b, row_bytes, cache_rows, decode_rows, false, sc_keep, 64, max_cells);
            if (l3) ++made;
            // Real log drops 1774 -> 1094 MiB after layer 3 (worst case even with prior retired buffer).
            free_b = mb(1094);
            for (int l = 7; l <= 39; l += 4) {
                if (qsa_gather_fits(free_b, row_bytes, cache_rows, decode_rows, true, sc_keep, 64, max_cells)) {
                    ++made;
                    free_b -= cache_bytes;
                }
            }
            check(l3 && made == 10 && free_b == mb(1094) - 9 * cache_bytes && free_b > mb(800),
                  "qsa gather grow3 ballast: all 10 trunk attention layers fit (1774 -> 1094 -> ~805 MiB free)");
            // Finding 3: chunk 2 (+264 KV + 64 pool) leaves ~477 MiB; chunk 3 MTP restore (104 MiB) would leave ~373 MiB (< 512),
            // so restore_mtp_bank shrinks shared rows to decode size first (preserving all 10 caches -> ~566 MiB free).
            const size_t after_c2 = free_b - mb(264 + 64);
            check(after_c2 > mb(470) && after_c2 < mb(485) && after_c2 - mb(104) < sc_keep &&
                  qsa_gather_mtp_action(after_c2, mb(104), sc_keep, slice64_rows, decode_rows, true) == GatherReclaim::ShrinkShared &&
                  qsa_gather_mtp_action(after_c2 + (slice64_bytes - decode_bytes), mb(104), sc_keep, decode_rows, decode_rows, true) == GatherReclaim::None &&
                  qsa_gather_mtp_action(mb(400), mb(104), sc_keep, decode_rows, decode_rows, true) == GatherReclaim::ReleaseAll &&
                  qsa_gather_mtp_action(mb(400), mb(104), sc_keep, decode_rows, decode_rows, false) == GatherReclaim::None,
                  "qsa gather MTP restore (806 -> 478 -> 374 MiB): shrinks shared rows first, releases all only if still short");
        }
        // Reproduce grow3 clean (np1_clean): layer 3 already present, layers 7..39 start at 1260 MiB (old code stopped at 1100 MiB).
        {
            size_t free_b = mb(1260);
            int made = 1;  // layer 3 already built
            for (int l = 7; l <= 39; l += 4) {
                if (qsa_gather_fits(free_b, row_bytes, cache_rows, decode_rows, true, sc_keep, 64, max_cells)) {
                    ++made;
                    free_b -= cache_bytes;
                }
            }
            check(made == 10 && free_b == mb(1260) - 9 * cache_bytes,
                  "qsa gather grow3 clean: all 10 trunk attention layers fit (1260 -> ~971 MiB free)");
        }
        // Finding 3: plan gather budget reflects real peak (~580 MiB for 10 shared trunk layers). qsa_gather_plan_bytes(11)
        // models 11 shared layers (+cache_bytes); MTP actually constructs with shared = false and always BF16 (attn_kv_fmt),
        // so its private gather costs cache + 64-query scratch + cell maps (~290 MiB), not ~32 MiB.
        const size_t plan10 = qsa_gather_plan_bytes(10, row_bytes, cache_rows, 131080, 64);
        const size_t plan11 = qsa_gather_plan_bytes(11, row_bytes, cache_rows, 131080, 64);
        const size_t mtp_map_bytes = size_t(131080) * 8;
        const size_t mtp_private_bf16 = qsa_gather_alloc_bytes(row_bytes, cache_rows, decode_rows, false, 64, 131080);
        check(plan10 > mb(575) && plan10 < mb(585) && plan11 > mb(607) && plan11 < mb(617) &&
              plan11 - plan10 == cache_bytes &&
              mtp_private_bf16 == cache_bytes + slice64_bytes + mtp_map_bytes && mtp_private_bf16 > mb(285) && mtp_private_bf16 < mb(295),
              "qsa gather plan budget: 10 shared trunk layers ~580 MiB; MTP private BF16 gather (shared = false) ~290 MiB");
        // Follow-up item 2: remaining plan bytes charge unbuilt trunk layers and shrunk-scratch regrowth (and full peak for grid).
        const size_t plan_map_bytes = size_t(131080) * 8;
        check(qsa_gather_remaining_bytes(10, 0, 0, row_bytes, cache_rows, 131080, 64, false) == plan10 &&
              qsa_gather_remaining_bytes(10, 1, slice64_rows, row_bytes, cache_rows, 131080, 64, false) == 9 * cache_bytes &&
              qsa_gather_remaining_bytes(10, 10, decode_rows, row_bytes, cache_rows, 131080, 64, false) == slice64_bytes &&
              qsa_gather_remaining_bytes(10, 10, slice64_rows, row_bytes, cache_rows, 131080, 64, false) == 0 &&
              qsa_gather_remaining_bytes(10, 3, decode_rows, row_bytes, cache_rows, 131080, 64, false) == 7 * cache_bytes + slice64_bytes &&
              qsa_gather_remaining_bytes(10, 10, slice64_rows, row_bytes, cache_rows, 131080, 64, true) == plan10 &&
              qsa_gather_remaining_bytes(10, 0, 0, SIZE_MAX / 2, cache_rows, 131080, 64, false) == SIZE_MAX &&
              qsa_gather_remaining_bytes(10, 1, 0, row_bytes, cache_rows, 131080, 64, false) == 9 * cache_bytes + slice64_bytes &&
              qsa_gather_remaining_bytes(0, 0, 0, row_bytes, cache_rows, 131080, 64, false) == 0 &&
              // Trunk-only split count (5, matching planned_host_gather_bytes) charges 0 when all 5 trunk layers are ready;
              // passing MTP-inclusive 6 instead is what previously over-charged one cache_bytes.
              qsa_gather_remaining_bytes(plan_attention_layers(10, 5, true, false), 5, slice64_rows, row_bytes, cache_rows, 131080, 64, false) == 0 &&
              qsa_gather_remaining_bytes(plan_attention_layers(10, 5, true, true), 5, slice64_rows, row_bytes, cache_rows, 131080, 64, false) == cache_bytes &&
              tqllm::prefill_add_sat(1024, SIZE_MAX) == SIZE_MAX && tqllm::prefill_add_sat(1024, 2048) == 3072 &&
              qsa_host_gather_max_cells(131000, 0) == 131072 + 2 * kFullStepMaxN &&
              qsa_host_gather_max_cells(131072, 131072) == 131072 + 2 * kFullStepMaxN &&
              qsa_host_gather_max_cells(0, 0) == 2 * kFullStepMaxN &&
              qsa_host_gather_need_cells(100, 17, 16) == 132 &&
              qsa_host_gather_need_cells(100, 1, 95) == 195 &&
              !qsa_gather_dpos_ready(1024, 2048, decode_rows, 16, 2051, true) &&
              !qsa_gather_dpos_ready(2048, 2048, 0, 16, 2051, true) &&
              !qsa_gather_dpos_ready(2048, 2048, 16, 16, 2051, true) &&
              qsa_gather_dpos_ready(2048, 2048, decode_rows, 16, 2051, true) &&
              !qsa_gather_dpos_ready(2048, 2048, decode_rows, 16, 2051, false) &&
              !qsa_gather_dpos_ready(2048, 2048, decode_rows, 17, 2051, true) &&
              !qsa_gather_dpos_ready(2048, 2048, decode_rows, 0, 2051, true) &&
              !qsa_gather_dpos_ready(2048, 0, decode_rows, 16, 2051, true) &&
              mtp_pending_reserve_bytes(true, false, true, mb(104)) == mb(104) + tqllm::kExpertBankMaxPadding &&
              mtp_pending_reserve_bytes(false, false, true, mb(104)) == 0 &&
              mtp_pending_reserve_bytes(true, true, true, mb(104)) == 0 &&
              mtp_pending_reserve_bytes(true, false, false, mb(104)) == 0 &&
              mtp_pending_reserve_bytes(true, false, true, 0) == 0 &&
              mtp_pending_reserve_bytes(true, false, true, SIZE_MAX) == SIZE_MAX &&
              keep_refill_ledger(true, true, false) &&
              keep_refill_ledger(false, true, true) &&
              !keep_refill_ledger(false, true, false) &&
              !keep_refill_ledger(false, false, true) &&
              !keep_refill_ledger(true, false, true) &&
              should_defer_refill(false, mb(104), mb(512), mb(512)) &&
              should_defer_refill(false, mb(104), mb(512), mb(400)) &&
              !should_defer_refill(false, mb(104), mb(512), mb(513)) &&
              !should_defer_refill(false, mb(104), 0, mb(400)) &&
              !should_defer_refill(false, 0, mb(512), mb(400)) &&
              !should_defer_refill(true, mb(104), mb(512), mb(400)) &&
              should_run_refill_rebuilds(false, 0) &&
              should_run_refill_rebuilds(true, mb(104)) &&
              !should_run_refill_rebuilds(false, mb(104)) &&
              qsa_gather_growth_fits(sc_keep + size_t(2048) * 8, row_bytes, 1024, 2048, decode_rows, decode_rows, sc_keep) &&
              !qsa_gather_growth_fits(sc_keep + size_t(2048) * 8 - 1, row_bytes, 1024, 2048, decode_rows, decode_rows, sc_keep) &&
              qsa_gather_growth_fits(sc_keep + size_t(qsa_gather_rows(48)) * (row_bytes + 8), row_bytes, 2048, 2048, decode_rows, qsa_gather_rows(48), sc_keep) &&
              !qsa_gather_growth_fits(sc_keep + size_t(qsa_gather_rows(48)) * (row_bytes + 8) - 1, row_bytes, 2048, 2048, decode_rows, qsa_gather_rows(48), sc_keep) &&
              qsa_gather_growth_fits(sc_keep + size_t(qsa_gather_rows(48)) * (row_bytes + 8) + size_t(2048) * 8, row_bytes, 1024, 2048, decode_rows, qsa_gather_rows(48), sc_keep) &&
              !qsa_gather_growth_fits(sc_keep + size_t(qsa_gather_rows(48)) * (row_bytes + 8) + size_t(2048) * 8 - 1, row_bytes, 1024, 2048, decode_rows, qsa_gather_rows(48), sc_keep) &&
              qsa_gather_growth_fits(0, row_bytes, 2048, 2048, decode_rows, decode_rows, sc_keep) &&
              plan10 == 10 * cache_bytes + slice64_bytes + plan_map_bytes,
              "qsa gather remaining bytes: charges unbuilt trunk layers, shrunk-scratch regrowth, and full peak on grid");
        // prefill_plan and apply_layer_outer_group saturate SIZE_MAX context_bytes / group terms instead of wrapping.
        {
            tqllm::PrefillShape ps;
            ps.hidden = 2048; ps.hc = 4; ps.expert_ff = 512; ps.topk = 8; ps.experts = 256; ps.layers = 40;
            ps.expert_block_bytes = 1699000; ps.wide_bf16 = true;
            tqllm::PrefillTuning pt;
            pt.chunk = 8192; pt.sub = 2048; pt.stage = 128; pt.arena_bytes = mb(128);
            pt.context_bytes = SIZE_MAX; pt.policy.all_experts_resident = true;
            const auto sat_ctx = tqllm::prefill_plan(ps, pt, 1024, size_t(16) << 30);
            pt.context_bytes = 0; pt.context_bytes_per_token = SIZE_MAX / 2;
            const auto sat_mul = tqllm::prefill_plan(ps, pt, 1024, size_t(16) << 30);
            tqllm::PrefillPlan outer_sat = sat_ctx;
            outer_sat.trunk_peak = size_t(4) << 30;
            outer_sat.catchup_peak = size_t(2) << 30;
            outer_sat.need = SIZE_MAX;
            tqllm::apply_layer_outer_group(outer_sat, size_t(8) << 30, size_t(16) << 30);
            const std::vector<std::pair<int, int>> spans = {{0, 1024}, {1024, 2048}, {2048, 3072}};
            const size_t g_sat = tqllm::prefill_mul_sat(size_t(layer_outer_group_tokens(spans, 3, 2)), SIZE_MAX / 2);
            check(sat_ctx.need == SIZE_MAX && sat_ctx.host_copies > 0 &&
                  sat_mul.need == SIZE_MAX && sat_mul.host_copies > 0 &&
                  outer_sat.need == SIZE_MAX && outer_sat.release == SIZE_MAX - (size_t(16) << 30) &&
                  g_sat == SIZE_MAX && tqllm::prefill_add_sat(outer_sat.need, 4096) == SIZE_MAX,
                  "prefill_plan and layer-outer saturation: SIZE_MAX context/group terms never wrap");
        }
        // Incremental scratch regrowth check for an existing gather (no cache or cell maps re-charged).
        const size_t slice24_bytes = row_bytes * size_t(qsa_gather_rows(24)) + size_t(qsa_gather_rows(24)) * 8;
        check(qsa_gather_fits(sc_keep + slice24_bytes, row_bytes, 0, decode_rows, false, sc_keep, 24, 0) &&
              !qsa_gather_fits(sc_keep + slice24_bytes - 1, row_bytes, 0, decode_rows, false, sc_keep, 24, 0),
              "qsa gather scratch regrowth: guards exact incremental rows for nb = 24");
        // Follow-up item 4: MTP reclaim threshold honors spare + kExpertBankMaxPadding and can_refill_lent_bytes.
        const size_t mtp_pad_keep = qsa_gather_mtp_keep_bytes(sc_keep, sc_keep);
        const size_t borderline_free = mb(104) + sc_keep + tqllm::kExpertBankMaxPadding - 1;
        check(mtp_pad_keep == sc_keep + tqllm::kExpertBankMaxPadding &&
              qsa_gather_mtp_action(borderline_free, mb(104), sc_keep, slice64_rows, decode_rows, true) == GatherReclaim::None &&
              qsa_gather_mtp_action(borderline_free, mb(104), mtp_pad_keep, slice64_rows, decode_rows, true) == GatherReclaim::ShrinkShared &&
              !tqllm::can_refill_lent_bytes(borderline_free, mb(104), sc_keep) &&
              tqllm::can_refill_lent_bytes(borderline_free + 1, mb(104), sc_keep) &&
              !tqllm::can_refill_lent_bytes(mb(104), mb(104), sc_keep) &&
              qsa_gather_mtp_keep_bytes(sc_keep, SIZE_MAX) == SIZE_MAX,
              "qsa gather MTP refill: padded keep triggers shrink/release and matches can_refill_lent_bytes");
        // Round 6: HostGatherEpoch isolates cross-instance (owner) and cross-slot (keys) cache state.
        {
            const int owner1 = 1, owner2 = 2, k1 = 1, k2 = 2;
            HostGatherEpoch ep;
            check(!ep.ok(0, &owner1, &k1), "host gather epoch: default rejects d_pos");
            ep.mark_fresh(0, &owner1);
            check(ep.ok(0, &owner1, &k1) && !ep.ok(0, &owner2, &k1) && !ep.ok(1, &owner1, &k1),
                  "host gather epoch: fresh_empty allows owner1 at matching epoch, rejects owner2 and stale epoch");
            ep.bind_keys(0, &owner1, &k1);
            check(ep.ok(0, &owner1, &k1) && !ep.ok(0, &owner1, &k2) && !ep.ok(0, &owner2, &k1),
                  "host gather epoch: binding slot0 keys blocks slot1 keys and owner2 even at same kv_epoch");
            ep.bind_keys(0, &owner1, &k2);
            check(ep.ok(0, &owner1, &k1) && !ep.ok(0, &owner1, &k2),
                  "host gather epoch: bind_keys does not overwrite already-bound slot keys");
            ep.mark_reset(0, &owner1, &k2);
            check(!ep.ok(0, &owner1, &k1) && ep.ok(0, &owner1, &k2),
                  "host gather epoch: mark_reset transfers validity to slot1 keys");
            ep.clear();
            check(!ep.ok(0, &owner1, &k2), "host gather epoch: clear invalidates entry");
        }
        const auto part = [](int cells, int rows, int width) { return qsa_gather_small_slice(cells, 131691, rows, width); };
        check(part(262176, decode_rows, 2051) == kQsaGatherDecodeQueries && part(262176, 5 * 2051, 2051) == 5 && !part(262176, 2050, 2051) &&
              !part(131072, decode_rows, 2051) && !part(262176, decode_rows, 0), "host gather: a slice that does not fit goes in parts through the existing rows");
        // Follow-up item 5: 64-query prefill refusal does not poison 16-query decode gather in the same bank_epoch.
        {
            HostGatherOom rec;
            check(!rec.skips(3, slice64_rows) && !rec.skips(3, decode_rows), "host gather oom: default skips nothing");
            rec.record(3, slice64_rows);
            check(rec.skips(3, slice64_rows) && !rec.skips(3, decode_rows) && !rec.skips(3, slice48_rows) &&
                  !rec.skips(4, slice64_rows),
                  "host gather oom: 64-query refusal skips 64, allows 16/48 in same epoch and 64 in next epoch");
            rec.record(3, decode_rows);
            check(rec.skips(3, decode_rows) && rec.skips(3, slice48_rows) && rec.skips(3, slice64_rows),
                  "host gather oom: smaller refusal lowers threshold for epoch");
            rec.record(4, slice64_rows);
            check(rec.skips(4, slice64_rows) && !rec.skips(4, decode_rows),
                  "host gather oom: new epoch replaces earlier smaller threshold");
            std::vector<HostGatherOom> ooms(2);
            ooms[0].record(7, slice64_rows);
            ooms[1].record(7, decode_rows);
            int dec_tried = 0, pf_tried = 0;
            kv_gathers_after_prompt(ooms, false, {0, 1}, [&](size_t l) {
                if (!ooms[l].skips(7, decode_rows)) ++dec_tried;
                if (!ooms[l].skips(7, slice64_rows)) ++pf_tried;
            });
            check(dec_tried == 1 && pf_tried == 0,
                  "kv_gathers_after_prompt(HostGatherOom): without mid-prompt move, layer 0 allows decode while skipping 64");
            dec_tried = 0;
            kv_gathers_after_prompt(ooms, true, {0, 1}, [&](size_t l) {
                if (!ooms[l].skips(7, decode_rows)) ++dec_tried;
            });
            check(dec_tried == 2,
                  "kv_gathers_after_prompt(HostGatherOom): mid-prompt move clears refusal records");
        }
        // Follow-up item 3: transactional QsaScratchState need() and shrink(0) under injected OOM faults.
        {
            struct FakeMem {
                int next_id = 1, op = 0, fail_at = -1, syncs = 0;
                std::set<void *> live;
                void * alloc(size_t) {
                    if (op++ == fail_at) throw std::runtime_error("out of memory");
                    void * p = reinterpret_cast<void *>(uintptr_t(next_id++ << 4));
                    live.insert(p);
                    return p;
                }
                void zero(void *, size_t) {
                    if (op++ == fail_at) throw std::runtime_error("out of memory");
                }
                size_t scan_temp(void *, void *, int n) { return size_t(n) * 4; }
                void sync() {
                    ++syncs;
                    if (op++ == fail_at) throw std::runtime_error("out of memory");
                }
                void free_one(void * p) { live.erase(p); }
            };
            // Fresh shared scratch: fail at every step (flags, map, zero, ctl, ctl zero, k, v, pos, list, sync).
            bool all_atomic = true;
            for (int f = 0; f < 10; ++f) {
                FakeMem mem; mem.fail_at = f;
                tqllm_cuda::QsaScratchState g;
                bool threw = false;
                try {
                    tqllm_cuda::qsa_scratch_need(
                        g, 64, 16, 1024, 1024,
                        [&](size_t b) { return mem.alloc(b); },
                        [&](void * p, size_t b) { mem.zero(p, b); },
                        [&](void * nf, void * nm, int n) { return mem.scan_temp(nf, nm, n); },
                        [&] { mem.sync(); },
                        [&](void * p) { mem.free_one(p); });
                } catch (const std::runtime_error &) { threw = true; }
                all_atomic = all_atomic && threw && mem.live.empty() && !g.has_any_buffer() &&
                             g.cells == 0 && g.rows == 0 && g.row_k_bytes == 0 && g.row_v_bytes == 0;
            }
            check(all_atomic, "qsa scratch need: fresh partial OOM at every step frees locals and leaves state empty");
            // Existing shared scratch: fail during growth (retired and old pointers must stay intact).
            {
                FakeMem mem;
                tqllm_cuda::QsaScratchState g;
                auto run = [&](int cells, int rows, int fail_at) {
                    mem.op = 0; mem.fail_at = fail_at;
                    tqllm_cuda::qsa_scratch_need(
                        g, cells, rows, 1024, 1024,
                        [&](size_t b) { return mem.alloc(b); },
                        [&](void * p, size_t b) { mem.zero(p, b); },
                        [&](void * nf, void * nm, int n) { return mem.scan_temp(nf, nm, n); },
                        [&] { mem.sync(); },
                        [&](void * p) { mem.free_one(p); });
                };
                run(64, 16, -1);
                const size_t base_live = mem.live.size();
                void * old_k = g.k; void * old_v = g.v; void * old_f = g.flags;
                bool threw = false;
                try { run(128, 32, 4); } catch (const std::runtime_error &) { threw = true; }
                check(threw && mem.live.size() == base_live && g.cells == 64 && g.rows == 16 &&
                      g.k == old_k && g.v == old_v && g.flags == old_f && g.retired.empty(),
                      "qsa scratch need: growth partial OOM preserves live buffers and retired list");
                run(128, 32, -1);
                check(g.cells == 128 && g.rows == 32 && g.retired.size() == 6 && g.retired_bytes > 0,
                      "qsa scratch need: growth retires replaced buffers with byte accounting");
                // shrink(dec_rows) when rows == 32 frees retired + shrinks cleanly.
                const size_t shrunk = tqllm_cuda::qsa_scratch_shrink(
                    g, 16, [&] { mem.sync(); }, [&](void * p) { mem.free_one(p); },
                    [&](int c, int r, size_t, size_t) { run(c, r, -1); });
                check(shrunk > 0 && g.rows == 16 && g.retired.empty() && g.retired_bytes == 0,
                      "qsa scratch shrink(16): frees retired buffers and shrinks rows cleanly");
                // shrink(0) when rows == 0 but buffers/retired remain must still free everything.
                void * stranded = mem.alloc(64);
                g.retired.push_back(stranded); g.retired_bytes += 64;
                g.rows = 0; g.row_k_bytes = 0; g.row_v_bytes = 0;
                const size_t freed_zero = tqllm_cuda::qsa_scratch_shrink(
                    g, 0, [&] { mem.sync(); }, [&](void * p) { mem.free_one(p); },
                    [&](int, int, size_t, size_t) { check(false, "shrink(0) must not reallocate"); });
                check(freed_zero > 0 && mem.live.empty() && !g.has_any_buffer() && g.cells == 0 && g.rows == 0,
                      "qsa scratch shrink(0): frees non-null and retired buffers even when rows == 0");
                const int syncs_before = mem.syncs;
                check(tqllm_cuda::qsa_scratch_shrink(
                          g, 0, [&] { mem.sync(); }, [&](void * p) { mem.free_one(p); },
                          [&](int, int, size_t, size_t) {}) == 0 && mem.syncs == syncs_before,
                      "qsa scratch shrink(0): empty scratch is a no-op without device sync");
            }
            // Scan mode partial OOM (temp alloc fails) + shrink(dec_rows) failure leaves state zeroed with no leaks.
            {
                FakeMem mem;
                tqllm_cuda::QsaScratchState g;
                g.scan = true; g.owned = true;
                mem.op = 0; mem.fail_at = 2;
                bool threw = false;
                try {
                    tqllm_cuda::qsa_scratch_need(
                        g, 64, 16, 1024, 1024,
                        [&](size_t b) { return mem.alloc(b); },
                        [&](void * p, size_t b) { mem.zero(p, b); },
                        [&](void * nf, void * nm, int n) { return mem.scan_temp(nf, nm, n); },
                        [&] { mem.sync(); },
                        [&](void * p) { mem.free_one(p); });
                } catch (const std::runtime_error &) { threw = true; }
                check(threw && mem.live.empty() && !g.has_any_buffer(),
                      "qsa scratch need (scan): temp OOM frees flags/map and leaves state empty");
                mem.op = 0; mem.fail_at = -1;
                tqllm_cuda::qsa_scratch_need(
                    g, 64, 32, 1024, 1024,
                    [&](size_t b) { return mem.alloc(b); },
                    [&](void * p, size_t b) { mem.zero(p, b); },
                    [&](void * nf, void * nm, int n) { return mem.scan_temp(nf, nm, n); },
                    [&] { mem.sync(); },
                    [&](void * p) { mem.free_one(p); });
                threw = false;
                try {
                    tqllm_cuda::qsa_scratch_shrink(
                        g, 16, [&] { mem.sync(); }, [&](void * p) { mem.free_one(p); },
                        [&](int c, int r, size_t kr, size_t vr) {
                            mem.op = 0; mem.fail_at = 1;
                            tqllm_cuda::qsa_scratch_need(
                                g, c, r, kr, vr,
                                [&](size_t b) { return mem.alloc(b); },
                                [&](void * p, size_t b) { mem.zero(p, b); },
                                [&](void * nf, void * nm, int n) { return mem.scan_temp(nf, nm, n); },
                                [&] { mem.sync(); },
                                [&](void * p) { mem.free_one(p); });
                        });
                } catch (const std::runtime_error &) { threw = true; }
                check(threw && g.rows == 0 && !g.k && !g.v && !g.pos && g.row_k_bytes == 0 && g.row_v_bytes == 0 &&
                      mem.live.size() == 3,
                      "qsa scratch shrink(16): failed realloc leaves rows=0, row_bytes=0, and keeps cell buffers valid");
                g.release_all([&](void * p) { mem.free_one(p); });
                check(mem.live.empty(), "qsa scratch release_all frees remaining scan cell buffers");
            }
        }
        // Genuinely low VRAM / 3.3 gate post-refill decode (150-512 MiB free) must still refuse safely without OOM.
        check(!qsa_gather_fits(mb(512), row_bytes, cache_rows, decode_rows, true, sc_keep, kQsaGatherDecodeQueries, max_cells),
              "qsa gather low VRAM: 512 MiB post-refill decode refuses to protect the 512 MiB reserve");
        check(!qsa_gather_fits(mb(400), row_bytes, cache_rows, decode_rows, true, sc_keep, kQsaGatherDecodeQueries, max_cells),
              "qsa gather low VRAM: 400 MiB free (3.3 gate) refuses safely");
        check(!qsa_gather_fits(mb(150), row_bytes, cache_rows, decode_rows, false, sc_keep, kQsaGatherDecodeQueries, max_cells),
              "qsa gather low VRAM: 150 MiB free refuses safely");
        check(!qsa_gather_fits(sc_keep + cache_bytes - 1, row_bytes, cache_rows, decode_rows, true, sc_keep, kQsaGatherDecodeQueries, max_cells) &&
              qsa_gather_fits(sc_keep + cache_bytes, row_bytes, cache_rows, decode_rows, true, sc_keep, kQsaGatherDecodeQueries, max_cells),
              "qsa gather boundary: exact 512 MiB + cache + tag/claim threshold for subsequent shared layer");
        // Tight prefill where first shared or MTP gather's 64-query allocation would dip below keep must refuse safely.
        const size_t first_prefill_need = cache_bytes + slice64_bytes + map_bytes;
        check(!qsa_gather_fits(mb(750), row_bytes, cache_rows, decode_rows, false, sc_keep, 64, max_cells) &&
              qsa_gather_fits(first_prefill_need + sc_keep, row_bytes, cache_rows, decode_rows, false, sc_keep, 64, max_cells) &&
              !qsa_gather_fits(first_prefill_need + sc_keep - 1, row_bytes, cache_rows, decode_rows, false, sc_keep, 64, max_cells),
              "qsa gather prefill first-layer boundary: guards 64-query rows + metadata without decode double-count");
        // Finding 6: overflow / negative / reserve_mb clamp safety.
        check(!qsa_gather_fits(SIZE_MAX, SIZE_MAX / 2, cache_rows, decode_rows, true, sc_keep, 64, max_cells) &&
              qsa_gather_alloc_bytes(SIZE_MAX / 2, cache_rows, decode_rows, true, 64, max_cells) == SIZE_MAX &&
              qsa_gather_rows(-5) == 0 &&
              qsa_gather_rows(INT_MAX) == INT_MAX &&
              select_prefill_reserve_bytes(true, LONG_MAX, true, true) == (size_t(std::min<uint64_t>(uint64_t(LONG_MAX), uint64_t(SIZE_MAX >> 20))) << 20),
              "qsa gather overflow safety: guards row_bytes*rows, negative/huge queries, and LONG_MAX reserve_mb");
        check(!qsa_gather_fits(mb(100), mb(200), 1, 0, true, sc_keep, kQsaGatherDecodeQueries, max_cells),
              "qsa gather underflow: free < need refuses cleanly");
        check(qsa_gather_fits(SIZE_MAX, row_bytes, cache_rows, decode_rows, true, sc_keep, 64, max_cells),
              "qsa gather max free: fits without need + keep overflow");
        // Quantized KV (half row size) halves only the K/V portion while keeping metadata exact.
        check(qsa_gather_alloc_bytes(row_bytes / 2, cache_rows, decode_rows, true, 64, max_cells) ==
              (row_bytes / 2) * size_t(cache_rows) + size_t(cache_rows) * 8,
              "qsa gather alloc: scales K/V with actual KV format row bytes and keeps tag/claim metadata");
        // Partial fit: 624 MiB free admits 3 layers (~527.6 MiB left) and refuses the 4th (< 512 + ~32.1 MiB).
        {
            size_t free_b = mb(624);
            int made = 0;
            for (int l = 7; l <= 39; l += 4) {
                if (qsa_gather_fits(free_b, row_bytes, cache_rows, decode_rows, true, sc_keep, 64, max_cells)) {
                    ++made;
                    free_b -= cache_bytes;
                }
            }
            check(made == 3 && free_b == mb(624) - 3 * cache_bytes,
                  "qsa gather partial fit: 624 MiB free admits 3 layers (~528 MiB left) and refuses the 4th");
        }
    }
    // #241: a multi-chunk prompt's K/V rows on the device come from the plan's leftover room, not a fixed decode window.
    // 16 GB 5060 Ti, 118947-token prompt + 256 reply in 28672-row chunks: the plan counts 2 x 16384 + 28672 rows; 11 K/V
    // layers of 2048 bytes a position; the card keeps ~2 GB free through the prefill. 16feb53a3 kept the counted rows
    // only (270 of 590 K pages on the host after chunk 0, every later chunk read old keys over PCIe: 54.9 s vs 3.2.0's 38 s).
    {
        const size_t want = 118947 + 256, counted = kv_device_rows(16384, 28672), row = 11 * size_t(2048), pg = size_t(2) << 20;
        const size_t round = 2 * 11 * pg;
        const auto bufs = [](size_t rows) { return std::vector<KvHeld>(22, KvHeld{1024, rows * 1024}); };  // K and V of 11 layers, each holding `rows`
        const auto at_share = bufs(counted);
        check(kv_plan_device_rows(want, counted, mb(2048), at_share, round) == want, "kv plan rows: the whole 119K request fits beside the plan -> all on the device");
        check(kv_plan_device_rows(want, counted, 0, at_share, round) == counted, "kv plan rows: no room left -> the counted rows only (old K/V streams to the host)");
        check(kv_plan_device_rows(want, counted, round, at_share, round) == counted, "kv plan rows: room below the page rounding adds no row");
        const size_t part = kv_plan_device_rows(want, counted, mb(512), at_share, round);
        check(part > counted && part < want && part == counted + (mb(512) - round) / row, "kv plan rows: part of the request fits -> the share grows by the room's rows, the rest streams");
        check(kv_plan_device_rows(4096, counted, 0, at_share, round) == 4096, "kv plan rows: a request below the counted rows keeps all of them");
        check(kv_plan_device_rows(want, counted, mb(2048), {}, round) == counted, "kv plan rows: no buffers -> the counted rows");
        // one row of room less moves at most one row to the host (no cliff), and more room never means fewer rows
        size_t prev = kv_plan_device_rows(want, counted, mb(1024), at_share, round); bool smooth = true;
        for (size_t s = mb(1024); s >= row; s -= row) {
            const size_t r = kv_plan_device_rows(want, counted, s - row, at_share, round);
            smooth = smooth && r <= prev && prev - r <= 1; prev = r;
        }
        check(smooth, "kv plan rows: one row of room less moves at most one row (no cliff)");
        // a resumed 114.5K turn on a 16 GB RTX 5080: 1980 MB of K/V on the device after its first chunk (92160 rows), 1135 MB free. Counted
        // from the share of 65536 rows it did not fit, and the last chunk read the rest over PCIe: 13.7 s, 3.0 s in a cold read
        const size_t turn = 114704, spare = mb(1135 - 384);
        check(kv_plan_device_rows(turn, 65536, spare, bufs(92160), round) == turn && kv_plan_device_rows(turn, 65536, spare, bufs(65536), round) < turn,
              "kv plan rows: rows that came back past the share count as held -> the resumed turn stays on the device");
        // half the buffers came back past the share, the others not: the average (78848 rows) would hand out room nobody has
        auto uneven = bufs(92160);
        for (size_t i = 11; i < 22; ++i) uneven[i].device_bytes = 65536 * 1024;
        check(kv_plan_device_rows(turn, 65536, round, uneven, round) == 65536, "kv plan rows: no room -> what other buffers hold gives this one nothing");
        const size_t got = kv_plan_device_rows(turn, 65536, round + mb(100), uneven, round);
        check(got == 65536 + mb(100) / (11 * 1024), "kv plan rows: only the short buffers pay until they reach the others");
        // a drafter layer without old rows does not undo what the trunk holds, and pays for its share too: nothing of it is mapped
        auto drafter = bufs(92160); drafter.push_back({1024, 0}); drafter.push_back({1024, 0});
        const size_t all_of_it = 22 * (turn - 92160) * 1024 + 2 * turn * 1024;
        check(kv_plan_device_rows(turn, 65536, round + all_of_it, drafter, round) == turn && kv_plan_device_rows(turn, 65536, round + all_of_it - 1, drafter, round) == turn - 1,
              "kv plan rows: an empty layer costs every row it gets, the share included");
        check(kv_plan_device_rows(turn, 65536, spare, drafter, round) > 92160, "kv plan rows: one short layer costs its own rows only");
        // the 1M context case: the request is far beyond the card, so the share is what the room holds and the rest streams
        const size_t big = kv_plan_device_rows(1000000, counted, mb(2048), at_share, round);
        check(big > counted && big < 1000000, "kv plan rows: a 1M request streams beyond the planned share");
    }
    // #538: a plan a few rows short moves what the next chunk needs, not every row before the last 16,384
    {
        const size_t pg = mb(2), row = 1024, per = pg / row;  // 2048 rows a page
        const auto moved = [&](size_t written, size_t end, size_t dev) { return kv_chunk_host_pages(written, end, dev, row, pg) * per; };
        check(moved(98304, 122245, 122077) <= per, "kv room: 168 rows short (the report) moves at most one page, not 82K rows");
        check(moved(98304, 122881, 122880) == per, "kv room: one row short, over a page end -> one page");
        check(moved(98304, 122880, 122880) == 0 && moved(98304, 100000, 122880) == 0, "kv room: exactly fits, or with room -> nothing moves");
        check(moved(98304, 122880, 24576) == 98304, "kv room: only the chunk itself fits -> every old row");
        check(moved(98304, 122880, 0) == 98304 && moved(99000, 122880, 0) == 98304, "kv room: no room -> the full pages, never the one being written");
        check(moved(98304, 122880, 65536) == 122880 - 65536, "kv room: far short -> the missing rows only");
        check(moved(0, 24576, 8192) == 0 && kv_chunk_host_pages(98304, 122880, 0, 0, pg) == 0 && kv_chunk_host_pages(98304, 122880, 0, row, 0) == 0,
              "kv room: nothing written, or no pages -> nothing moves");
        // read buffers refused during the prompt are asked for again only when this prompt moved pages between two chunks, and
        // then by every layer after all of them gave their pages back: 11 layers free 56 MB each, a buffer needs 32 MB and
        // 1 GB left. Layer 0 asks while its own 56 MB are the only ones back, is refused, and that mark must not stand.
        for (const bool moved_pages : {true, false}) {
            std::vector<uint64_t> refused(11, 7);  // all refused while the chunks ran
            std::vector<size_t> layers; std::vector<char> made(11, 0);
            size_t free = mb(700);
            const auto ask = [&](size_t l) { if (made[l] || refused[l] == 7) return;
                                             if (free < mb(32) + mb(1024)) { refused[l] = 7; return; } made[l] = 1; free -= mb(32); };
            for (size_t l = 0; l < 11; ++l) { free += mb(56); ask(l); layers.push_back(l); }  // the move after the prompt
            free += mb(128);                                                                  // the prompt's scratch
            kv_gathers_after_prompt(refused, moved_pages, layers, ask);
            const auto n = std::count(made.begin(), made.end(), char(1));
            check(moved_pages ? made[0] && n == 11 : n == 0, moved_pages ? "kv gathers: after a move inside the prompt every layer asks again once the memory is back"
                                                                         : "kv gathers: without a move inside the prompt a refusal stands");
        }
        // a 250K prompt in chunks of 24576 on a card for 100000 rows: the device never holds more than its pages, each page
        // moves once, in all what the request is short of; the short pieces after a move (< 1 page) move nothing
        size_t host = 0, most_dev = 0; int moves = 0, small_moves = 0;
        const std::vector<size_t> ends = {24576, 49152, 73728, 98304, 122800, 122840, 122880, 147456, 172032, 196608, 221184, 245760, 250000};
        for (size_t i = 0; i + 1 < ends.size(); ++i) {
            const size_t h = std::max(host, moved(ends[i], ends[i + 1], 100000));
            if (h > host) { ++moves; small_moves += ends[i + 1] - ends[i] < per; }
            host = h; most_dev = std::max(most_dev, (ends[i + 1] + per - 1) / per * per - host);
        }
        check(most_dev <= (100000 + per - 1) / per * per && host == (250000 + per - 1) / per * per - (100000 + per - 1) / per * per,
              "kv room: a long prompt keeps to its device rows and moves in all only what is missing");
        check(moves == 7 && small_moves == 0, "kv room: short pieces after a move move nothing");
        // --split layer on two 24 GB cards: each holds half the layers and keeps every row up to 131072, as after the prompt
        const int two = kv_world(true, false, 2);
        check(two == 2 && kv_world(true, true, 2) == 1 && kv_world(false, false, 2) == 1, "kv room: cards that share the K/V of a sequence");
        check(!kv_chunk_moves(98304, 122880, 90112, 32768, two) && !kv_chunk_moves(131072, 139264, 90112, 32768, two),
              "kv room: two cards move nothing between chunks up to 131072 rows");
        check(kv_chunk_moves(139264, 147456, 90112, 32768, two) && kv_chunk_moves(98304, 122880, 90112, 32768, 1),
              "kv room: past that, or on one card, old pages may move");
        check(!kv_chunk_moves(98304, 90112, 90112, 32768, 1), "kv room: a chunk the device holds moves nothing");
        // the rows the device can hold for the next chunk: what is held + free - scratch - rounding, at most the plan's
        const std::vector<KvHeld> held(22, KvHeld{row, mb(96), pg});  // 98304 rows each
        check(kv_chunk_device_rows(122077, held, mb(1071), mb(384)) == 122077, "kv room: free memory for the plan's rows -> the plan's rows");
        check(kv_chunk_device_rows(122077, held, mb(384 + 44), mb(384)) == 98304, "kv room: no spare memory -> what is held now");
        check(kv_chunk_device_rows(122077, held, mb(384 + 44 - 22), mb(384)) == 97280, "kv room: free memory under the scratch -> rows go back for it");
        check(kv_chunk_device_rows(122077, held, 0, mb(9000)) == 0 && kv_chunk_device_rows(5, {}, 0, 0) == 5, "kv room: limits");
        // the plan counts pages where it can: a request that fits in whole pages is not cut by the rounding allowance
        const size_t round = 22 * pg, want = 122409, need = 22 * ((want + per - 1) / per * pg - mb(96));
        check(kv_plan_device_rows(want, 65536, need, held, round) == want, "kv plan rows: the whole request fits in pages -> all of it on the device");
        const size_t less = kv_plan_device_rows(want, 65536, need - 1, held, round);
        check(less < want && less > 98304, "kv plan rows: one byte less -> the rows with the rounding allowance");
    }
    // #241 review: host pages are a prefix of the written pages. A page model of KvBuf (1 = host): the constructor gives
    // the share to the oldest pages, so a state import that copies past the share in at once had the newest rows on the
    // host after device ones (host_rows() = 0); kv_fill_host_pages moves the share to the newest. Decode writing page by
    // page past the share keeps the prefix only when each written page is promoted first (oldest device page to the host,
    // ensure_range_on_device), which attention_core now does for decode blocks too.
    {
        const size_t pg = size_t(2) << 20, share = 8 * pg, pages = 32;
        auto made = [&] { std::vector<uint8_t> h(pages, 1); size_t d = 0;
                          for (auto & x : h) if (kv_page_on_device(d, pg, share)) { x = 0; d += pg; }
                          return h; };
        check(kv_host_is_prefix({1, 1, 0, 0}, 4) && kv_host_is_prefix({0, 0, 1, 1}, 2) && !kv_host_is_prefix({0, 1, 0}, 3) &&
              !kv_host_is_prefix({0, 0, 1}, 3), "kv prefix: host pages must lead the written pages");
        check(!kv_host_holds_rows({0, 0, 1, 1}, 2) && !kv_host_holds_rows({1, 1}, 0) && kv_host_holds_rows({1, 0, 0}, 2) &&
              kv_host_holds_rows({0, 0, 1}, 9), "kv rows on the host: unwritten host pages do not count (#441)");
        check(!kv_host_is_prefix(made(), 20), "kv prefix: the constructor's layout filled past the share breaks it (the import bug)");
        for (size_t w : {size_t(4), size_t(8), size_t(9), size_t(20), pages}) {
            auto h = made(); const size_t front = kv_fill_host_pages(w * pg, pg, share, 0);
            size_t d = 0; for (auto x : h) if (!x) d += pg;
            for (size_t i = 0; i < front; ++i) if (!h[i]) { h[i] = 1; d -= pg; }
            for (size_t i = w; i-- > front;) if (h[i]) { if (!kv_page_on_device(d, pg, share)) break; h[i] = 0; d += pg; }
            check(kv_host_is_prefix(h, w), "kv prefix: an import of " + std::to_string(w) + " pages keeps host pages first");
            check(d <= share, "kv prefix: the import stays within the share");
            check(w <= 8 || std::count(h.begin(), h.begin() + long(w), 0) == 8, "kv prefix: the share holds the newest written pages");
        }
        check(kv_fill_host_pages(20 * pg, pg, share, 15) == 15, "kv fill: kv_to_host's front wins when it is larger");
        check(kv_fill_host_pages(4 * pg, pg, SIZE_MAX, 0) == 0, "kv fill: no share -> nothing to the host");
        for (bool promote : {false, true}) {
            auto h = made(); size_t d = share;
            for (size_t w = 1; w <= pages; ++w) {  // page w - 1 is written now
                if (promote && h[w - 1]) {
                    if (!kv_page_on_device(d, pg, share)) { size_t old = 0; while (h[old]) ++old; h[old] = 1; d -= pg; }
                    h[w - 1] = 0; d += pg;
                }
                if (!kv_host_is_prefix(h, w)) { check(!promote, "kv prefix: decode past the share with promotion keeps host pages first"); break; }
            }
            if (!promote) check(!kv_host_is_prefix(h, pages), "kv prefix: decode past the share without promotion breaks it (the decode bug)");
        }
    }
    // Flash-Next: 512 experts, top-10; one slot in every layer of the IQ3_S / tqLLM file is 94.8 MB
    MemShape fn; fn.attention_layers = 12; fn.kv_heads = 2; fn.head_dim = 256; fn.index_dim = 128; fn.experts = 512; fn.topk = 10;
    const size_t slot = mb(94.8);

    // context keep: one sequence keeps 1 GB at every context (its tiered banks lend a long prompt what it needs); several
    // sequences keep 256 MB, 2 GB past 64K; host K/V lowers the state
    {
        MemRun a; a.context = 65536; MemRun b = a; b.context = 65537; MemRun np2 = a; np2.sequences = 2; MemRun np2b = np2; np2b.context = 65537;
        check(context_keep(fn, a).reserve == 1024 * kMiB && context_keep(fn, b).reserve == 1024 * kMiB,
              "one sequence: reserve 1 GB (256 MB ran 3090 GSM8K decodes out of memory), also past 64K (3090 128K decode, 11-19)");
        check(context_keep(fn, MemRun{262144}).reserve == 1024 * kMiB, "one sequence at 256K: 1 GB");
        check(context_keep(fn, np2).reserve == 256 * kMiB, "several sequences to 64K: 256 MB (their keep holds a state per extra sequence)");
        check(context_keep(fn, np2b).reserve == 2048 * kMiB, "several sequences past 64K: 2 GB");
        MemRun dev; dev.context = 160000; MemRun host = dev; host.kv_host = true;
        check(context_keep(fn, host).state < context_keep(fn, dev).state, "host K/V: old positions leave the device state");
        MemRun shortk = host; shortk.context = 60000;
        check(context_keep(fn, shortk).state == context_keep(fn, MemRun{60000}).state, "host K/V moves nothing up to twice the kept window");
        MemRun small; small.context = 8192;
        check(context_keep(fn, small).state < context_keep(fn, dev).state, "state grows with the context");
    }

    // RTX 3090, 128K server (context 160000), one sequence, 1.4.2 M1 start: 17675 MB free without banks. Until 11-19 it kept
    // 2304 MB (2 GB reserve + 256 MB) -> 162 slots; with the 1 GB reserve it keeps 1280 MB -> 172 slots (rc170d at context
    // 131072: 156 -> 169 slots, json 123.8 -> 138.2 tok/s, 128K decode 75.5 tok/s, texts equal). The second round measured
    // 235 MB of rebuild extra -> 1515 MB kept
    {
        MemRun r; r.context = 160000; r.kv_host = true;
        const SlotPlan p = auto_slot_plan(fn, r, mb(17675), slot, 0);
        check(p.keep == 1280 * kMiB, "3090 128K keeps 1280 MB (got " + std::to_string(p.keep / kMiB) + ")");
        check(p.slots == 172, "3090 128K first round 172 slots (got " + std::to_string(p.slots) + ")");
        const SlotPlan q = auto_slot_plan(fn, r, mb(17673), slot, 0, 235 * kMiB);
        check(q.keep == 1515 * kMiB && q.slots == 170, "3090 128K second round 1515 MB kept, 170 slots (got " + std::to_string(q.slots) + ")");
        check(q.tiers && q.tier_keep == 256 * kMiB, "one sequence: tiered banks, the refill leaves 256 MB");
        check(q.tier_a < q.slots && q.tier_a > q.verify_min, "tier A below the target and above the verify floor");
        check(q.drafts == 5 && q.adaptive, "3090 one sequence: adaptive drafts up to 5 (not every expert resident)");
    }

    // GB10, one sequence: 106035 MB free, 1280 MB kept -> every expert resident (512); drafts must be 7 as with a pinned
    // slots=512 manifest (1.4.1 drafted 5: 104 vs 122 tok/s, fixed in 1.4.2)
    {
        MemRun r; r.context = 81920;
        const SlotPlan p = auto_slot_plan(fn, r, mb(106035), slot, 0);
        check(p.slots == 512, "GB10: every expert resident");
        check(p.drafts == 7, "GB10 slots=auto: 7 drafts (1.4.1 regression) (got " + std::to_string(p.drafts) + ")");
    }

    // RTX 3090 --np 8, 8192 per slot (64K total), 1.4.1 gate: measured one-sequence state 286 MB -> 7 x 286 + 256 + 256 =
    // 2514 MB kept, 145 slots; several sequences keep the manifest's drafts and no tiers
    {
        MemRun r; r.context = 8192; r.sequences = 8;
        const SlotPlan p = auto_slot_plan(fn, r, mb(16298), slot, 286 * kMiB);
        check(p.keep == 2514 * kMiB, "3090 np 8 keeps 2514 MB, no per-request K/V up front (got " + std::to_string(p.keep / kMiB) + ")");
        check(p.slots == 145, "3090 np 8: 145 slots (keeping every request's 8K K/V cost 19, 11-05)");
        check(p.tiers && p.drafts == 3, "np 8: tiered banks, manifest drafts");
        // the draft cutoff today's batch_drafts applies at 145 slots: 8 sequences x 1 row x top-10 fit, 2 rows do not
        check(batch_drafts(8, p.drafts, fn.topk, 145, fn.experts) == 0, "3090 np 8: no drafts per slot at 145 slots (the np 8 limit)");
        check(batch_drafts(16, p.drafts, fn.topk, p.slots, fn.experts) == -1, "np 16: not even one row per slot fits (serial steps)");
        MemRun cached = r; cached.caching = true;
        // with the prompt cache each slot keeps its full-context estimate even when the one-sequence probe measured less
        check(auto_slot_plan(fn, cached, mb(16298), slot, 1024).keep > auto_slot_plan(fn, r, mb(16298), slot, 1024).keep,
              "prompt cache: every slot keeps its full context, not the short probe");
    }

    // RTX 3090 --np 12 x 8K (11-05): ran out of memory with 84 MB free; a request now makes room at its start
    {
        const size_t kv = sequence_kv_bytes(fn, 3300);
        check(request_shrink_bytes(fn, 3300, kv + 256 * kMiB, 256 * kMiB) == 0, "room for the request's K/V: nothing to give back");
        check(request_shrink_bytes(fn, 3300, 84 * kMiB, 256 * kMiB) == kv + 256 * kMiB - 84 * kMiB, "84 MB free: the banks give back the rest");
        // 16 GB np 4 (11-09): a new sequence's PLE histories (~280 MB) were not counted, the reserve went to them and the
        // running requests' next step failed for memory (HTTP 500)
        const size_t fixed = 284 * kMiB;
        check(request_shrink_bytes(fn, 3300, kv + 256 * kMiB, 256 * kMiB, fixed) == fixed, "a new sequence's fixed state is given back too");
        // 3090 np 4 with the prompt cache (11-18): admission counts the rows a new cached sequence allocates, and those
        // are sized by the request (plus next-turn room), not by the slot context
        check(multi_sequence_rows(true, 45, 384, 32768) == cached_sequence_rows(45, 384, 32768), "prompt cache: one sequence's sizing");
        check(multi_sequence_rows(true, 45, 384, 32768) < 8192, "a short chat does not hold the whole slot context");
        check(multi_sequence_rows(true, 30000, 1500, 32768) == 32768, "never more than the slot context");
        check(multi_sequence_rows(false, 400, 0, 32768) == 416, "no prompt cache: the request's rows");
        check(request_shrink_bytes(fn, multi_sequence_rows(true, 400, 0, 32768), sequence_kv_bytes(fn, 416) + 256 * kMiB, 256 * kMiB) > 0,
              "room for the request's rows is not room for a cached sequence");
        check(sequence_kv_bytes(fn, 8192) == size_t(fn.attention_layers) * (2 * 8192 * 2 * 256 * 2 + 8192 * 128 * 4 + 2048 * 4), "K/V bytes per sequence");
    }
    // small card (12 GB): the keep is 512 MB; with the CPU pool (--exact off) the drafts stay inside its 4-row block
    {
        MemRun r; r.context = 16384; r.small_card = true; r.pool_rows = kCpuPoolRows;
        const SlotPlan p = auto_slot_plan(fn, r, mb(9000), slot, 0);
        check(p.keep == 512 * kMiB, "small card keeps 512 MB");
        check(p.drafts + 1 <= kCpuPoolRows && !p.adaptive, "small card: fixed drafts within the CPU pool block");
        check(p.verify_min == verify_slot_min(p.drafts, fn.topk), "small card: the verify floor follows the plan's drafts");
        check(p.tier_keep == 512 * kMiB, "small card: the refill keeps 512 MB");
    }
    // the same card running exact (no CPU pool): the plan drafts and floors on the adaptive block the engine runs, not on a
    // 4-row pool block that is not there (11-12: the plan assumed 3 drafts / a 40-slot floor while the engine drafted 5)
    {
        MemRun r; r.context = 16384; r.small_card = true;
        const SlotPlan p = auto_slot_plan(fn, r, mb(9000), slot, 0);
        check(p.drafts == 5 && p.adaptive, "exact small card: the plan's 5-draft adaptive block");
        check(p.verify_min == verify_slot_min(5, fn.topk), "exact small card: the verify floor follows 5 drafts");
    }
    // Quantized QSA KV formats (qsa-q8 = 544 B/head-pair -> 1088 B/pos for kvheads=2, qsa-q8q4 = 832 B/pos) + ring indexer
    {
        MemShape q4_bf; q4_bf.attention_layers = 10; q4_bf.kv_heads = 2; q4_bf.head_dim = 256; q4_bf.index_dim = 128; q4_bf.experts = 256; q4_bf.topk = 8;
        MemShape q4_q8 = q4_bf; q4_q8.kv_pos_bytes = 1088;
        MemShape q4_q84 = q4_bf; q4_q84.kv_pos_bytes = 832;
        MemRun r80; r80.context = 81920; r80.kv_host = false;
        MemRun r256; r256.context = 262144; r256.kv_host = false;
        check(sequence_kv_bytes(q4_q8, 81920) < sequence_kv_bytes(q4_bf, 81920), "qsa-q8 80K state smaller than bf16");
        check(context_keep(q4_q84, r256).state < size_t(2600) * kMiB, "qsa-q8q4 256K state fits under 2.6 GiB (got " + std::to_string(context_keep(q4_q84, r256).state / kMiB) + " MiB)");
        check(context_keep(q4_q8, r80).state < size_t(1100) * kMiB, "qsa-q8 80K state fits under 1.1 GiB (got " + std::to_string(context_keep(q4_q8, r80).state / kMiB) + " MiB)");
        // --np 4 --context 140000 --kv-unified with qsa-q8 keeps 256 MiB reserve and measured state (not 2048 MiB + full state x 4)
        MemRun r_kvu; r_kvu.context = 140000; r_kvu.sequences = 4; r_kvu.caching = true; r_kvu.kv_unified = true; r_kvu.dflash = true;
        check(context_keep(q4_q8, r_kvu).reserve == 256 * kMiB, "kv_unified multi-slot reserve is 256 MiB even past 64K");
        MemRun r_no_kvu = r_kvu; r_no_kvu.kv_unified = false;
        check(context_keep(q4_q8, r_no_kvu).reserve == 2048 * kMiB, "quantized KV past 64K without kv_unified keeps 2048 MiB multi-slot reserve");
        check(keep_state(q4_q8, r_kvu, context_keep(q4_q8, r_kvu).state, 171 * kMiB) == 171 * kMiB,
              "kv_unified multi-slot uses measured per-slot fixed state even with prompt cache on");
        check(!unified_kv_budget_exceeded(0, 140000, 140000, 140000), "solo request never refused by shared KV budget");
        check(!unified_kv_budget_exceeded(2, 100000, 40000, 140000), "shared KV budget admits up to exact budget");
        check(unified_kv_budget_exceeded(2, 100000, 40001, 140000), "shared KV budget refuses when active rows exceed budget");
    }

    // small-card default kv_host_keep (16384): 64K context with kv_host offloads positions past 32K, freeing device
    // state for extra expert slots unless the user explicitly overrides kv_host_keep
    {
        MemRun big64; big64.context = 65536; big64.kv_host = true; big64.small_card = false;
        MemRun sm64; sm64.context = 65536; sm64.kv_host = true; sm64.small_card = true;
        MemRun sm64_ovr = sm64; sm64_ovr.kv_host_keep = 32768;
        check(effective_kv_host_keep(big64) == 32768 && effective_kv_host_keep(sm64) == 16384 && effective_kv_host_keep(sm64_ovr) == 32768,
              "effective kv_host_keep: 16384 default on small cards, 32768 on big cards or when overridden");
        const ContextKeep k_big = context_keep(fn, big64), k_sm = context_keep(fn, sm64), k_ovr = context_keep(fn, sm64_ovr);
        check(k_sm.state < k_big.state && k_big.state - k_sm.state >= 384 * kMiB,
              "small card at 64K with kv_host: offloads old K/V past 32K (frees >=384 MiB on 12-layer Flash-Next)");
        check(k_ovr.state == k_big.state, "explicit kv_host_keep=32768 override on small card disables offload at 64K");
        // Qwen4-35B-A3B (10 attention layers, 256 experts, top-8, ~61.9 MB/slot) on a 16 GB card at 64K:
        MemShape q4; q4.attention_layers = 10; q4.kv_heads = 2; q4.head_dim = 256; q4.index_dim = 128; q4.experts = 256; q4.topk = 8;
        const size_t q4_slot = mb(61.9);
        const SlotPlan p_def = auto_slot_plan(q4, sm64, mb(11500), q4_slot, 0);
        const SlotPlan p_ovr = auto_slot_plan(q4, sm64_ovr, mb(11500), q4_slot, 0);
        check(p_def.tier_a > p_ovr.tier_a, "16 GB Qwen4 at 64K: default kv_host_keep=16384 raises tier_a slots (" +
              std::to_string(p_def.tier_a) + " vs " + std::to_string(p_ovr.tier_a) + ")");
        check(p_def.drafts == 5 && p_def.adaptive && p_def.verify_min == verify_slot_min(5, 8),
              "16 GB Qwen4 without CPU pool: adaptive 5 drafts and 48-slot verify floor");
    }

    // fit check after the banks: slots=auto borrows, a fixed count that cannot hold the context is refused with a smaller one
    {
        MemRun r; r.context = 160000; r.kv_host = true;
        const ContextKeep k = context_keep(fn, r);
        check(fit_max_slots(k, k.state + k.reserve, false, false, 160, 160 * slot) == -1, "fits: no refusal");
        check(fit_max_slots(k, 1024 * kMiB, true, false, 160, 160 * slot) == -1, "slots=auto: a long prompt borrows banks");
        const int m = fit_max_slots(k, 1024 * kMiB, false, false, 160, 160 * slot);
        check(m >= 0 && m < 160, "fixed slots that cannot hold the context: suggest fewer (got " + std::to_string(m) + ")");
        check(size_t(160 - m) * slot >= k.state + k.reserve - 1024 * kMiB, "the suggestion frees enough for the context");
    }

    // The prefill plan follows the prompt length and the sizes fixed at start, not what the previous request left free.
    // 11-12: at 16 GB the same 25.3K prompt took one chunk of 25600 or two of 21504 depending on the free memory it found
    // (+-1 s of TTFT), and since a chunk boundary picks the top-k of the layer-major prefill, the text followed it.
    {
        // Flash-Next GSQ-RCO IQ3_S as the 16 GB cap leaves it: 5,324,800 B an expert, 64-expert staging slices, a 3800 MB
        // arena, 160 MB dense pool, 2024 MB workspace (--prefill-reserve-mb 1000), a 162 MB MTP bank and a 10496 MB plan
        // room (free + bank bytes at start, pool trimmed, 256 MB steps: the engine's "prefill plan room" line)
        tqllm::PrefillShape s; s.hidden = 2560; s.hc = 4; s.expert_ff = 640; s.topk = 10; s.experts = 512; s.layers = 48;
        s.expert_block_bytes = 5324800; s.wide_bf16 = true;
        const size_t room = mb(10496), mtp = mb(162);
        // the request's K/V state: the engine sizes it for prompt + 192 tokens + 16, in 1 KiB steps (fn_engine_prefill)
        const auto tune_for = [&](size_t prompt) {
            return [&, prompt](int chunk, int block) {
                tqllm::PrefillTuning t; t.chunk = chunk; t.sub = block; t.stage = 64; t.dense_cache_bytes = mb(160);
                t.workspace_bytes = mb(2024); t.mtp_bank_bytes = mtp;
                t.arena_bytes = tqllm::prefill_arena_req(mb(3800), chunk, block, 24);
                const int cap = int(std::min<size_t>(32768, (prompt + 192 + 16 + 1023) / 1024 * 1024));
                t.context_bytes = tqllm::prefill_context_bytes(cap, block, 12, 2, 256, 128);
                return t;
            };
        };
        const auto t25 = tune_for(25318);
        const tqllm::PrefillChoice c = tqllm::prefill_choice(s, t25, 25318, room, mtp, 0, 25600, 2048);
        check(c.chunk == 18432 && c.block == 2048, "25.3K at 16 GB: 2 chunks of 18432, block 2048 (got chunk " +
              std::to_string(c.chunk) + ", block " + std::to_string(c.block) + ")");
        check(!c.park_heads, "25.3K: the heads' 635 MB cannot make it one chunk");
        check(tqllm::prefill_plan(s, t25(25600, 2048), 25318, 0).need > room + mtp, "one chunk of 25600 does not fit");
        check(tqllm::prefill_plan(s, t25(21504, 512), 25318, 0).need > room + mtp, "21504 MB is 45 MB short as well");
        // the leftover state: banks resident or half released, the same room and the same plan
        const tqllm::PlanRoom a = tqllm::plan_room(room, mb(591), mb(10037), mb(200), 0, 0);
        const tqllm::PlanRoom b = tqllm::plan_room(room, mb(1571), mb(9017), mb(200), 0, 0);
        check(a.from_budget && b.from_budget && a.room == room && b.room == room, "both leftover states plan with the fixed room");
        const tqllm::PrefillChoice ca = tqllm::prefill_choice(s, t25, 25318, a.room, mtp, 0, 25600, 2048);
        const tqllm::PrefillChoice cb = tqllm::prefill_choice(s, t25, 25318, b.room, mtp, 0, 25600, 2048);
        check(ca.chunk == cb.chunk && ca.block == cb.block && ca.chunk == c.chunk, "chunk and block do not follow the leftover state");
        // a session that cannot give the room plans with what it has, and is flagged (not silent): 400 + 1000 MB
        const tqllm::PlanRoom thin = tqllm::plan_room(room, mb(400), mb(1000), 0, 0, 0);
        check(!thin.from_budget && thin.room == mb(1400), "a short session plans with what it has (flagged)");
        // a prompt inside the engine chunk gets its own length; more room buys one chunk
        const tqllm::PrefillChoice small = tqllm::prefill_choice(s, tune_for(1217), 1217, room, 0, 0, 2048, 2048);
        check(small.chunk == 2048 && !small.park_heads, "1.2K: its own 2 KiB chunk");
        const tqllm::PrefillChoice big = tqllm::prefill_choice(s, t25, 25318, mb(12416), mtp, 0, 25600, 2048);
        check(big.chunk == 25600, "25.3K with 1.9 GB more room: one chunk of 25600 (got " + std::to_string(big.chunk) + ")");
    }

    {   // #271: the turn grid is a constant of the server. RTX 5080 16 GB, Qwen4-35B-A3B UD-IQ4_XS at 128K, kv_host_keep 16384:
        // the engine's lines give the plan (chunk 24576 / 2048: trunk 9823 MB, catch-up 6953; / 1024: 9566; 28672 / 512: 10360),
        // the room and the grid each server printed on its first turn and again after a 29.8K prompt had built the gathers.
        tqllm::PrefillShape s; s.hidden = 2048; s.hc = 4; s.expert_ff = 512; s.topk = 8; s.experts = 256; s.layers = 40;
        s.expert_block_bytes = 1699000; s.wide_bf16 = true;
        const size_t mtp = mb(104);
        const int context = 131072, whole = context - 16;
        const auto tune = [&](bool built, bool grid) {
            return [=](int chunk, int block) {
                tqllm::PrefillTuning t; t.chunk = chunk; t.sub = block; t.stage = 128; t.dense_cache_bytes = mb(160);
                t.workspace_bytes = mb(2024); t.mtp_bank_bytes = mtp;
                t.arena_bytes = tqllm::prefill_arena_req(mb(3800), chunk, block, 16);
                t.context_bytes = tqllm::prefill_context_bytes(context, block, 10, 2, 256, 128, 4, 2048, 2048, true, kv_device_rows(16384, chunk)) +
                                  (plan_counts_gathers(true, true, context, 16384, built, grid) ? mb(320) : 0);
                return t;
            };
        };
        const auto near = [&](size_t bytes, double want) { return bytes > mb(want - 2) && bytes < mb(want + 2); };
        const auto p24 = tqllm::prefill_plan(s, tune(false, true)(24576, 2048), 29754, 0), p28 = tqllm::prefill_plan(s, tune(false, true)(28672, 512), 31909, 0);
        check(near(p24.trunk_peak, 9823) && near(p24.catchup_peak, 6953) && near(p28.trunk_peak, 10360) && near(p28.catchup_peak, 7016),
              "#271: the modelled plan is the server's own (chunk and catch-up peaks)");
        const auto pick = [&](double room, bool built, bool grid) {
            const auto c = tqllm::prefill_choice(s, tune(built, grid), whole, mb(room), mtp, 0, 32768, 2048);
            return std::vector<int>{c.chunk, c.block};
        };
        // what moved: the gathers counted only until they were built (plan room 11776 MB, then 11520 MB)
        check(pick(11776, false, false) == std::vector<int>({24576, 2048}) && pick(11776, true, false) == std::vector<int>({28672, 512}),
              "#271: at 11776 MB the old plan moved the grid from 24576 / 2048 to 28672 / 512");
        check(pick(11520, false, false) == std::vector<int>({24576, 1024}) && pick(11520, true, false) == std::vector<int>({24576, 2048}),
              "#271: at 11520 MB it kept the grid and moved the selection block from 1024 to 2048");
        for (const double room : {10496., 11008., 11520., 11776., 12032., 13056.})
            check(pick(room, true, true) == pick(room, false, true) && pick(room, false, true) == pick(room, false, false),
                  "#271: the grid's plan is the first turn's, whether or not the gathers are built (room " + std::to_string(int(room)) + " MB)");
        // the turn of the report on that constant grid: resumed at the kept 24576, its chunk 21504: one chunk (it read
        // [24576, 28672) + [28672, 45176) on the moved grid)
        const auto pieces = [](int from, int P, int grid, int ch) {
            std::vector<int> e; for (int b = from; b < P; b = e.back()) e.push_back(turn_piece_end({}, b, P, turn_piece_chunk({}, from, P, grid, ch))); return e; };
        check(pieces(24576, 45176, pick(11776, true, true)[0], 21504) == std::vector<int>({45176}), "#271: the resumed 45.2K turn is one chunk");
        check(pieces(24576, 45176, 28672, 21504) == std::vector<int>({28672, 45176}), "#271: on the moved grid it was two");
        // #387: at 12048 MB (shifted +16 MB for the +9 MB net GPU pf_idx tail table) block 2048 does not fit beside a 28672
        // chunk (320 MB gathers counted), and the grid took block 512, ~10 MB to spare (4.50 s/chunk vs 3.41 s/chunk at 24576)
        const auto choose = [&](double room, bool built, bool step) {
            return tqllm::prefill_choice(s, tune(built, true), whole, mb(room), mtp, 0, 32768, 2048, 2048, step); };
        const auto was = choose(12048, true, false), now = choose(12048, true, true);
        check(was.chunk == 28672 && was.block == 512 && now.chunk == 24576 && now.block == 2048,
              "#387: at 12048 MB the grid is 24576 / 2048, before 28672 / 512 (got " + std::to_string(now.chunk) + " / " + std::to_string(now.block) + ")");
        for (int room = 6144; room <= 16384; room += 128) {
            const auto o = choose(room, true, false), n = choose(room, true, true), first = choose(room, false, true);
            const std::string at = " (room " + std::to_string(room) + " MB)";
            check(n.chunk == first.chunk && n.block == first.block, "#387: one choice per server, gathers built or not" + at);
            check(o.block > 512 || o.chunk <= 18432 ? n.chunk == o.chunk && n.block == o.block : n.chunk < o.chunk && n.block == 2048 && n.need < o.need,
                  "#387: only a grid above 18432 with block 512 moves, one step down with the whole block, and needs less" + at);
            check(!o.need || (n.need && n.need <= mb(room) + mtp), "#387: the new choice fits wherever the old one did" + at);
        }
        // --turn-chunks fast reads plain chunks: the grid's block beside the request's own chunk did not fit
        check(tqllm::prefill_plan(s, tune(true, true)(28672, 2048), whole, 0).need > mb(12032) + mtp, "#400: a 28672 chunk with the grid's block 2048 is past the room");
        const auto once = tqllm::prefill_choice(s, tune(true, true), 28672, mb(12032), mtp, 0, 32768, 2048, 2048, true), plain = tqllm::prefill_choice(s, tune(true, true), 28672, mb(12032), mtp, 0, 32768, 2048, 2048, false);
        check(once.chunk == plain.chunk && once.block == plain.block, "#387: a prompt one chunk reads whole is not split for the block");
        check(!plan_counts_gathers(true, true, 32768, 16384, false, true) && !plan_counts_gathers(false, true, context, 16384, false, true) &&
                  !plan_counts_gathers(true, false, context, 16384, false, true) && !plan_counts_gathers(true, true, context, 16384, true),
              "no gathers in the plan: K/V within the decode window, no host K/V, no QSA, or (a request's own plan) already built");
        // Multi-slot small card (`np = 2`): with +144 MB room (12032 MB), step_block_max=512 picks 28672 / 1024;
        // passing turn_grid_step_block_max(true, 2) = 1024 steps down to 24576 / 2048 with lower need.
        const int slots2_ctx = 65536, slots2_whole = slots2_ctx - 16;
        const auto tune_s2 = [&](int chunk, int block) {
            tqllm::PrefillTuning t = tune(false, true)(chunk, block);
            t.context_bytes = tqllm::prefill_context_bytes(slots2_ctx, block, 10, 2, 256, 128, 4, 2048, 2048, true, kv_device_rows(16384, chunk)) + mb(320);
            return t;
        };
        const auto s2_old = tqllm::prefill_choice(s, tune_s2, slots2_whole, mb(12032), mtp, 0, 32768, 2048, 2048, true, 512);
        const auto s2_new = tqllm::prefill_choice(s, tune_s2, slots2_whole, mb(12032), mtp, 0, 32768, 2048, 2048, true,
                                                  tqllm::flashnext::turn_grid_step_block_max(true, 2));
        check(s2_old.chunk == 28672 && s2_old.block == 1024 &&
              s2_new.chunk == 24576 && s2_new.block == 2048 && s2_new.need < s2_old.need,
              "multi-slot small card steps down from 28672/1024 to 24576/2048 via turn_grid_step_block_max");
    }

    // Section 4: unified request_shrink_bytes uses context_keep().reserve and probe fixed state stripped of probe K/V
    {
        const size_t probe_total = 286 * kMiB, probe_kv = 26 * kMiB;
        const size_t fixed = extra_sequence_fixed_bytes(probe_total, probe_kv);
        check(fixed == 260 * kMiB, "probe K/V stripped from seq_fixed so request K/V is not double-counted");
        check(extra_sequence_fixed_bytes(10 * kMiB, 20 * kMiB) == 0, "seq_fixed saturates at 0 if probe_kv exceeds total");

        MemRun np4_64k; np4_64k.context = 65536; np4_64k.sequences = 4;
        MemRun np4_128k; np4_128k.context = 131072; np4_128k.sequences = 4;
        const size_t req_kv = sequence_kv_bytes(fn, 4096);
        // Existing model in slot: omits seq_fixed, keeps 256 MiB reserve <= 64K and 2048 MiB > 64K
        check(request_shrink_bytes(fn, np4_64k, 4096, req_kv + 256 * kMiB, fixed, true) == 0,
              "unified shrink: live model <=64K fits with 256 MiB reserve");
        check(request_shrink_bytes(fn, np4_128k, 4096, req_kv + 256 * kMiB, fixed, true) == (2048 - 256) * kMiB,
              "unified shrink: >64K uses context_keep().reserve (2048 MiB) instead of hardcoded 256 MiB");
        // Fresh slot (has_model=false): adds fixed non-KV probe measurement once beside request K/V
        check(request_shrink_bytes(fn, np4_64k, 4096, req_kv + 256 * kMiB, fixed, false) == fixed,
              "unified shrink: new slot counts stripped seq_fixed once");
    }

    // V100 16 GB DFlash2 slots=auto reserve + REAP-128E full residency:
    // On .77 V100 (11,606 MiB free before banks, 46.3 MiB/slot for TQ_XS-v2 FNT-512), 512 MiB keep picked 239/256 slots
    // and OOMed on short DFlash2 prompts; dflash=true reserves 864 MiB (-> 232/256 slots), while REAP-128E keeps 128/128.
    {
        MemShape q4_256; q4_256.attention_layers = 10; q4_256.kv_heads = 2; q4_256.head_dim = 256; q4_256.index_dim = 128;
        q4_256.experts = 256; q4_256.topk = 8;
        MemShape q4_128 = q4_256; q4_128.experts = 128;
        const size_t fnt_slot = mb(46.3);
        MemRun r_mtp; r_mtp.context = 65536; r_mtp.kv_host = true; r_mtp.small_card = true;
        MemRun r_dfl = r_mtp; r_dfl.dflash = true;
        const SlotPlan p256_mtp = auto_slot_plan(q4_256, r_mtp, mb(11606), fnt_slot, 0);
        const SlotPlan p256_dfl = auto_slot_plan(q4_256, r_dfl, mb(11606), fnt_slot, 0);
        const SlotPlan p128_dfl = auto_slot_plan(q4_128, r_dfl, mb(11606), fnt_slot, 0);
        check(p256_mtp.keep == 512 * kMiB && p256_dfl.keep == 864 * kMiB && p256_dfl.slots <= 232 && p256_dfl.slots < p256_mtp.slots,
              "V100 16 GB DFlash2 slots=auto reserves 864 MiB and drops 256E slots to leave room for verify buffers");
        check(p128_dfl.slots == 128 && p128_dfl.drafts == 7,
              "V100 16 GB REAP-128E fits 128/128 resident experts with >4.8 GiB headroom even with DFlash2 reserve");
    }

    // #267: small-card resumed prefill over VMM host K/V:
    // 1. Sized plans skip already-allocated layers in check_att, so ledger_resident_credit must not subtract them again.
    // 2. Unwritten VMM host pages in [written_rows, prompt_end) promoted by ensure_range_on_device count toward host_kv_back.
    // 3. kv_to_device keeps only the trunk reserve needed after bringing written pages back instead of a fixed 3 GiB floor.
    {
        const size_t MB = kMiB;
        check(ledger_resident_credit(true, 616 * MB, 160 * MB, 4100 * MB, 3746 * MB) == 0,
              "#267: sized plan must not double-credit resident K/V + indexer keys");
        check(ledger_resident_credit(false, 616 * MB, 160 * MB, 4100 * MB, 3746 * MB) == 354 * MB,
              "#267: general plan credits resident K/V up to plan context delta");
        check(ledger_resident_credit(false, 924 * MB, 198 * MB, 11015 * MB, 9566 * MB) == 1122 * MB,
              "#267: #241 r3 general plan credit preserved");
        check(ledger_resident_credit(true, 924 * MB, 198 * MB, 11015 * MB, 9566 * MB) == 0,
              "#267: sized plan credit is zero when check_att excluded allocated layers");

        const size_t pg = 2 * MB, cap = 50176, row = 1024;
        std::vector<uint8_t> on_host((cap * row + pg - 1) / pg, 1);  // 25 pages total
        const size_t written = 28672;  // 14 pages [0..13]
        for (size_t i = 0; i < 14; ++i) on_host[i] = 0;
        const size_t prompt_end = 45115;  // pages 14..22 (9 pages = 18 MiB) must promote to device
        check(kv_prefill_host_promote_bytes(on_host, pg, cap * row, cap, written, prompt_end, 14 * pg, 64 * MB, true) == 9 * pg,
              "#267: unwritten VMM host pages in [written, prompt_end) counted for promotion");
        for (size_t i = 0; i < 6; ++i) on_host[i] = 1;  // pages 0..5 written on host
        check(kv_prefill_host_promote_bytes(on_host, pg, cap * row, cap, written, prompt_end, 8 * pg, 64 * MB, true) == 15 * pg,
              "#267: written host pages (6) + unwritten prompt pages (9) both counted when move_kv_back=true");
        check(kv_prefill_host_promote_bytes(on_host, pg, cap * row, cap, written, prompt_end, 8 * pg, 64 * MB, false) == 9 * pg,
              "#267: only unwritten prompt pages (9) counted when move_kv_back=false");
        check(kv_prefill_host_promote_bytes(on_host, pg, cap * row, cap, written, prompt_end, 32 * pg, 32 * pg, true) == 0,
              "#267: share_bytes ceiling caps host pages that can move to device");

        check(kv_to_device_keep_free(2416 * MB, 616 * MB, 512 * MB) == 1800 * MB,
              "#267: small-chunk resumed turn uses dynamic headroom below 3 GiB so host pages move back");
        check(kv_to_device_keep_free(10929 * MB, 352 * MB, 512 * MB) == 10577 * MB,
              "#267: large turn keeps full post-KV trunk need free");
        check(kv_to_device_keep_free(400 * MB, 200 * MB, 512 * MB) == 512 * MB,
              "#267: tiny turn keeps planned workspace reserve floor");

        // The K/V a grown conversation moved to the host comes back past its buffer's share (kv_to_device does not look at it), so
        // the plan counts all of it when the free memory and the banks hold it. A 122K turn on a 16 GB RTX 5080 counted
        // 572 MB, moved 1936 MB and ran out of memory.
        check(kv_back_counted(572 * MB, 1936 * MB, 9000 * MB, 11776 * MB) == 1936 * MB, "K/V back: all of it counted when the banks make the room");
        check(kv_back_counted(572 * MB, 1936 * MB, 11000 * MB, 11776 * MB) == 1348 * MB, "K/V back: else what still fits");
        check(kv_back_counted(572 * MB, 1936 * MB, 12000 * MB, 11776 * MB) == 572 * MB, "K/V back: never less than the plan already holds");
        check(kv_back_counted(616 * MB, 616 * MB, 9000 * MB, 11776 * MB) == 616 * MB, "K/V back: nothing past the share, nothing added");
        {
            // one buffer, 2 MB pages of 2048 rows: 40 written pages, 30 of them on the host, the prompt writes 20 more
            std::vector<uint8_t> on(100, 1); std::fill(on.begin() + 30, on.begin() + 40, uint8_t(0));
            const size_t pg = 2 * MB, bytes = 100 * pg, cap = 100 * 2048;
            const auto back = [&](size_t share_pages) { return kv_back(on, pg, bytes, cap, 40 * 2048, 60 * 2048, 10 * pg, share_pages * pg); };
            check(back(16).all() == 30 * pg, "K/V back: past the share new pages take the old ones' place, so only the written ones count");
            check(back(70).all() == 50 * pg, "K/V back: the written and the new pages fit in the share");
            check(back(45).all() == 35 * pg, "K/V back: the share ends within the new pages");
            check(back(16).fresh == 6 * pg && back(70).fresh == 20 * pg && back(10).fresh == 0, "K/V back: new pages the share has room for");
            // two such buffers with room for 50 of 70 pages: the first may not take the second one's new pages
            const auto one = back(45);
            check(kv_back_written(2 * one.written, 2 * one.all(), 2 * one.all(), 2 * one.fresh) == 60 * pg, "K/V back: all counted -> all written rows come back");
            check(kv_back_written(2 * one.written, 50 * pg, 2 * one.all(), 2 * one.fresh) == 10 * pg, "K/V back: a part counted -> the new pages of every buffer keep their room");
            check(kv_back_written(60 * pg, 30 * pg, 70 * pg, 40 * pg) == 0, "K/V back: no room beside the new pages -> nothing moves");
        }
    }

    // Section 5: shrink_banks_to_fit retries with padding when CUDA bank-rebuild overhead leaves free VRAM slightly short
    {
        const size_t MB = kMiB;
        const size_t pad40 = request_shrink_pad_bytes(40);
        check(pad40 == 40 * tqllm::kExpertBankMaxPadding && pad40 > 15 * MB && pad40 < 17 * MB,
              "request_shrink_pad_bytes(40) scales from kExpertBankMaxPadding (~16 MiB on 40 layers)");
        auto run_case = [&](size_t initial_free, size_t need, bool retry_if_short,
                            std::vector<size_t> & wants, const std::vector<int> & shrunk_counts,
                            const std::vector<size_t> & next_free) -> bool {
            size_t idx = 0, cur_free = initial_free;
            return shrink_banks_to_fit(
                initial_free, retry_if_short, 16 * MB,
                [&](size_t free_b) { return free_b >= need ? 0 : need - free_b; },
                [&](size_t want) {
                    wants.push_back(want);
                    const int s = idx < shrunk_counts.size() ? shrunk_counts[idx] : 0;
                    if (s > 0 && idx < next_free.size()) cur_free = next_free[idx];
                    ++idx;
                    return s;
                },
                [&] { return cur_free; });
        };

        // (a) Single-pass concurrent convergence: 452 MiB free vs 525 MiB needed; round 0 requests
        // 73 + 8 = 81 MiB, gains 76 MiB (528 MiB >= 525 MiB) -> returns true in 1 call (no second rebuild).
        std::vector<size_t> wants;
        check(run_case(452 * MB, 525 * MB, true, wants, {6}, {528 * MB}) &&
                  wants == std::vector<size_t>({81 * MB}),
              "shrink_banks_to_fit: round 0 half-pad converges in 1 pass when banks give enough back");

        // (b) Multi-round fallback under heavy overhead: round 0 requests 73 + 8 = 81 MiB, gains only 60 MiB
        // (512 MiB, 13 MiB short), round 1 requests 13 + 16 = 29 MiB and reaches 538 MiB.
        wants.clear();
        check(run_case(452 * MB, 525 * MB, true, wants, {6, 2}, {512 * MB, 538 * MB}) &&
                  wants == std::vector<size_t>({81 * MB, 29 * MB}),
              "shrink_banks_to_fit: retries with full pad when half-padded round 0 still leaves a shortfall");

        // (c) Tiny 1 MiB shortfall losing on round 0 (524 -> 523 MiB on 1 + 8 = 9 MiB) -> round 1 requests
        // 2 + 16 = 18 MiB and reaches 539 MiB.
        wants.clear();
        check(run_case(524 * MB, 525 * MB, true, wants, {2, 2}, {523 * MB, 539 * MB}) &&
                  wants == std::vector<size_t>({9 * MB, 18 * MB}),
              "shrink_banks_to_fit: allows padded round 1 even when round 0 yields net <= 0 free gain");

        // (d) Banks already at batching floor (do_shrink returns 0): terminates immediately.
        wants.clear();
        check(!run_case(452 * MB, 525 * MB, true, wants, {0}, {}) &&
                  wants == std::vector<size_t>({81 * MB}),
              "shrink_banks_to_fit: stops immediately when banks cannot shrink below floor");

        // (e) Padded retry yields no free-VRAM gain (fr_next <= fr on round 1): stops before round 2.
        wants.clear();
        check(!run_case(452 * MB, 525 * MB, true, wants, {2, 1, 1}, {512 * MB, 512 * MB, 540 * MB}) &&
                  wants == std::vector<size_t>({81 * MB, 29 * MB}),
              "shrink_banks_to_fit: stops after round 1 when padded retry makes no free-VRAM progress");

        // (f) Already fits: 0 shrink calls.
        wants.clear();
        check(run_case(600 * MB, 525 * MB, true, wants, {1}, {610 * MB}) && wants.empty(),
              "shrink_banks_to_fit: makes zero shrink calls when initial free already suffices");

        // (g) retry_if_short == false: requests bare shortfall (73 MiB, zero pad) and stops after 1 round.
        wants.clear();
        check(!run_case(452 * MB, 525 * MB, false, wants, {6, 2}, {512 * MB, 538 * MB}) &&
                  wants == std::vector<size_t>({73 * MB}),
              "shrink_banks_to_fit: respects retry_if_short=false and runs 1 unpadded round");
    }

    // Section 6 (.11 RTX 3090 24 GB UD-IQ4_XS, --np 4 --kv-unified --context 140000 -ctk q8_0 -ctv q4_0):
    // Startup probe measured 102 MiB (94 MiB fixed + 8 MiB KV) with 19,957 MiB free before post-bank draft/embd
    // uploads (19,139 MiB free after ~818 MiB uploads), 65 MiB per expert slot (256 experts = 16,640 MiB).
    // Without counting the shared --context KV (1,304.5 MiB) and multi-slot pool growth (~1.28 GiB to 4.5-5.2 GB),
    // startup kept only 818 MiB and oversized to 256 slots, forcing banks to shrink mid-run (2,778 misses, 619 ms TTFT).
    {
        MemShape q4_ud;
        q4_ud.attention_layers = 10; q4_ud.kv_heads = 2; q4_ud.head_dim = 256;
        q4_ud.index_dim = 128; q4_ud.experts = 256; q4_ud.topk = 10; q4_ud.kv_pos_bytes = 832;
        const size_t slot_ud = 65 * kMiB, meas = 102 * kMiB;

        MemRun r_long;
        r_long.context = 140000; r_long.sequences = 4; r_long.caching = true;
        r_long.kv_unified = true; r_long.dflash = true;
        const size_t arena_dec = 160 * kMiB, drafter_b = 591 * kMiB;
        r_long.pool_headroom = multi_slot_pool_headroom(r_long.small_card, false, r_long.sequences, true, meas);
        const ContextKeep ck_long = context_keep(q4_ud, r_long);
        const SlotPlan p_long = auto_slot_plan(q4_ud, r_long, 19963 * kMiB, slot_ud, meas);
        // Must reserve >= shared --context KV (1,304.5 MiB) + 3 extra slot states (306 MiB) + reserve (256) +
        // pool headroom (408 MiB) without double-counting already-allocated arena_decode + drafter_b, so all 256
        // resident slots (16,640 MiB, leaving 3,243 MiB free) and batched DFlash2 + dflash draft head fit cleanly.
        check(p_long.keep >= ck_long.state + 3 * meas + ck_long.reserve + r_long.pool_headroom,
              "kv_unified 140K keeps shared context KV + multi-slot pool headroom (got " +
              std::to_string(p_long.keep / kMiB) + " MiB)");
        check(p_long.slots == 256,
              "3090 UD-IQ4_XS 140K keeps all 256 resident slots without losing DFlash2 fast head (got " +
              std::to_string(p_long.slots) + ")");

        // Short context (8192) keeps small KV (~76 MiB) and still fits all 256 experts (zero short-context loss).
        MemRun r_short = r_long;
        r_short.context = 8192;
        const SlotPlan p_short = auto_slot_plan(q4_ud, r_short, 19963 * kMiB, slot_ud, meas);
        check(p_short.slots == 256,
              "3090 UD-IQ4_XS 8K keeps all 256 slots resident (got " + std::to_string(p_short.slots) + ")");

        // Regression: pool_headroom must not double-count arena_decode + drafter_bytes into dropping DFlash2 or
        // resident 256 slots when 3,243 MiB remain free after filling 256 banks.
        const size_t keep_dfl = dflash_check_keep_bytes(p_long.keep, r_long.pool_headroom);
        check(keep_dfl < p_long.keep && keep_dfl + arena_dec + drafter_b <= 3243 * kMiB &&
                  3243 * kMiB > keep_dfl + 768 * kMiB,
              "3090 UD-IQ4_XS 140K keeps batched DFlash2 and draft head at 3,243 MiB free after 256 banks");
        // Regression: on a 24 GB card with ~780 MiB held by a display server (19,268 MiB free without banks),
        // size_banks(p_long.keep) leaves 2,628 MiB free after 256 banks, below keep_dfl + arena_dec + drafter_b
        // (2,874 MiB), which drops batched DFlash2. dflash_bank_keep_bytes reserves the full DFlash2 floor up front.
        const int partial_np = np_max(false, 0, q4_ud.experts);
        const bool res_np4 = should_reserve_batched_dflash(true, false, 4, partial_np);
        const size_t bank_keep_dfl = res_np4
            ? dflash_bank_keep_bytes(p_long.keep, keep_dfl, arena_dec, drafter_b, false)
            : p_long.keep;
        const int d_slots = tqllm::auto_expert_slots(19268 * kMiB, bank_keep_dfl, slot_ud, q4_ud.experts);
        check(res_np4 && d_slots == 252 &&
                  batched_dflash_min_free_bytes(keep_dfl, arena_dec, drafter_b, false) == keep_dfl + arena_dec + drafter_b &&
                  batched_dflash_min_free_bytes(864 * kMiB, arena_dec, drafter_b, true) == 864 * kMiB &&
                  batched_dflash_min_free_bytes(SIZE_MAX - 10, arena_dec, drafter_b, false) == SIZE_MAX &&
                  batched_dflash_min_free_bytes(1, SIZE_MAX, drafter_b, false) == SIZE_MAX &&
                  bank_keep_dfl == keep_dfl + arena_dec + drafter_b &&
                  batched_dflash_fits_after_banks(19268 * kMiB - size_t(d_slots) * slot_ud, keep_dfl, arena_dec, drafter_b) &&
                  !batched_dflash_fits_after_banks(19268 * kMiB - 256 * slot_ud, keep_dfl, arena_dec, drafter_b) &&
                  !batched_dflash_fits_after_banks(SIZE_MAX - 1, SIZE_MAX - 10, arena_dec, drafter_b, false) &&
                  batched_dflash_fits_after_banks(SIZE_MAX, SIZE_MAX - 10, arena_dec, drafter_b, false) &&
                  dflash_bank_keep_bytes(bank_keep_dfl + 128 * kMiB, keep_dfl, arena_dec, drafter_b, false) ==
                      bank_keep_dfl + 128 * kMiB &&
                  dflash_bank_keep_bytes(864 * kMiB, 864 * kMiB, arena_dec, drafter_b, true) == 864 * kMiB &&
                  dflash_bank_keep_bytes(p_long.keep, SIZE_MAX - 10, arena_dec, drafter_b, false) == SIZE_MAX,
              "dflash_bank_keep_bytes reserves batched DFlash2 floor (252 slots via auto_expert_slots) with saturating min-free helper");

        // Regression (--np > 16): partial residency is illegal above np_max(false, 0, experts) == 16, so bank_keep
        // must not rise above need and shed slots below 256 before the drop-DFlash2 check can recover.
        const bool res_np16 = should_reserve_batched_dflash(true, false, 16, partial_np);
        const bool res_np17 = should_reserve_batched_dflash(true, false, 17, partial_np);
        const bool res_np20 = should_reserve_batched_dflash(true, false, 20, partial_np);
        const size_t bank_keep_np20 = res_np20
            ? dflash_bank_keep_bytes(p_long.keep, keep_dfl, arena_dec, drafter_b, false)
            : p_long.keep;
        check(partial_np == 16 && res_np16 && !res_np17 && !res_np20 &&
                  bank_keep_np20 == p_long.keep &&
                  tqllm::auto_expert_slots(19268 * kMiB, bank_keep_np20, slot_ud, q4_ud.experts) == 256,
              "np > 16 does not raise bank_keep or shed expert slots before dropping batched DFlash2");

        // Regression (dual-drafter mtp+dflash on --np > 1): spec_step() disables batched DFlash2 when mtp_cache is
        // present and spec_advance() falls back to MTP when non-resident, so bank_keep must stay at need (256/256).
        const bool res_dual = should_reserve_batched_dflash(true, true, 4, partial_np);
        const size_t bank_keep_dual = res_dual
            ? dflash_bank_keep_bytes(p_long.keep, keep_dfl, arena_dec, drafter_b, false)
            : p_long.keep;
        check(!res_dual && !should_reserve_batched_dflash(false, false, 4, partial_np) &&
                  bank_keep_dual == p_long.keep &&
                  tqllm::auto_expert_slots(19268 * kMiB, bank_keep_dual, slot_ud, q4_ud.experts) == 256,
              "dual-drafter mtp+dflash on --np > 1 keeps full 256/256 residency instead of shedding for unused DFlash2");

        // Regression (--split layer peer-triggered post-bank resize): Rank 1 with active batched DFlash2 and
        // fr_after >= post_need must keep bank_keep (252 slots) instead of resizing back to post_need (256 slots).
        const size_t peer_resize_keep = post_bank_resize_keep_bytes(true, true, 2628 * kMiB, p_long.keep, bank_keep_dfl);
        check(peer_resize_keep == bank_keep_dfl &&
                  tqllm::auto_expert_slots(19268 * kMiB, peer_resize_keep, slot_ud, q4_ud.experts) == 252 &&
                  post_bank_resize_keep_bytes(true, true, p_long.keep - 1, p_long.keep, bank_keep_dfl) == p_long.keep &&
                  post_bank_resize_keep_bytes(true, false, 2628 * kMiB, p_long.keep, bank_keep_dfl) == p_long.keep &&
                  post_bank_resize_keep_bytes(false, true, 2628 * kMiB, p_long.keep, bank_keep_dfl) == p_long.keep &&
                  post_bank_resize_keep_bytes(true, true, 4000 * kMiB, bank_keep_dfl + 128 * kMiB, bank_keep_dfl) ==
                      bank_keep_dfl + 128 * kMiB,
              "post_bank_resize_keep_bytes preserves batched DFlash2 floor (252 slots) on peer-triggered --split layer resize");

        // Regression: warm reuse of an already-allocated 129K slot (own_have=129121) only checks incremental growth,
        // so 627 MiB free does not shrink banks on warm TTFT probes.
        check(request_shrink_bytes(q4_ud, r_long, 129137, 627 * kMiB, meas, true, 129121) == 0 &&
              request_shrink_bytes(q4_ud, r_long, 129137, 627 * kMiB, meas, false, 0) > 0,
              "warm reuse subtracts own_have K/V so 627 MiB free triggers 0 shrink while a cold 129K slot requests space");

        // LRU release order: slot 0 started first (older conv_) but used last (last_used=10);
        // slot 1 started second and remained idle (last_used=2): slot 1 goes first.
        const std::vector<size_t> order = lru_idle_slot_order({{0, 10}, {1, 2}, {2, 7}});
        check(order == std::vector<size_t>({1, 2, 0}),
              "lru_idle_slot_order evicts least-recently-used slot 1 ahead of older-conv recently-used slot 0");

        // Cost comparison rule: full-resident 24 GB card reclaims idle chats before breaking 256-slot residency,
        // while a 16 GB small/partial-bank card shrinks banks down to floor first so a 20K chat stays warm.
        check(reclaim_idle_before_bank_shrink(false, 256, 256) &&
                  !reclaim_idle_before_bank_shrink(false, 240, 256) &&
                  !reclaim_idle_before_bank_shrink(true, 160, 256) &&
                  !reclaim_idle_before_bank_shrink(true, 256, 256),
              "reclaim_idle_before_bank_shrink protects full-resident 256-slot GPUs and prefers bank shrink first on small/partial cards");

        // Post-bank head/embedding upload resize check + --split layer rank agreement:
        // single-rank checks (min_all no-op)
        auto noop_min = [](int &) {};
        check(post_bank_needs_resize(false, 256, 1500 * kMiB, 2000 * kMiB, noop_min),
              "post_bank_needs_resize: single rank triggers resize when free < need");
        check(!post_bank_needs_resize(false, 256, 2000 * kMiB, 2000 * kMiB, noop_min),
              "post_bank_needs_resize: single rank skips resize when free >= need");
        check(!post_bank_needs_resize(true, 162, 1500 * kMiB, 2000 * kMiB, noop_min),
              "post_bank_needs_resize: small card skips resize even when free < need");
        check(!post_bank_needs_resize(false, 1, 1500 * kMiB, 2000 * kMiB, noop_min),
              "post_bank_needs_resize: 1-slot bank skips resize even when free < need");

        // 2-rank --split layer simulation: pass 1 collects each rank's vote passed to min_all,
        // pass 2 applies agreed = min(v0, v1) to both ranks cleanly.
        struct RankState { bool small_card; int slots; size_t free_after; size_t need; };
        auto split_two = [&](RankState r0, RankState r1, bool expect_resize) {
            int v0 = 0, v1 = 0;
            (void) post_bank_needs_resize(r0.small_card, r0.slots, r0.free_after, r0.need, [&](int & v) { v0 = v; });
            (void) post_bank_needs_resize(r1.small_card, r1.slots, r1.free_after, r1.need, [&](int & v) { v1 = v; });
            const int agreed = std::min(v0, v1);
            const bool out0 = post_bank_needs_resize(r0.small_card, r0.slots, r0.free_after, r0.need, [&](int & v) { v = agreed; });
            const bool out1 = post_bank_needs_resize(r1.small_card, r1.slots, r1.free_after, r1.need, [&](int & v) { v = agreed; });
            return out0 == expect_resize && out1 == expect_resize;
        };
        check(split_two({false, 256, 3500 * kMiB, 2000 * kMiB}, {false, 256, 3000 * kMiB, 2000 * kMiB}, false),
              "post_bank_needs_resize split: both ranks have enough room -> neither resizes");
        check(split_two({false, 256, 3500 * kMiB, 2000 * kMiB}, {false, 256, 1500 * kMiB, 2000 * kMiB}, true),
              "post_bank_needs_resize split: rank 1 short triggers lockstep resize on both ranks");
        check(split_two({false, 256, 1500 * kMiB, 2000 * kMiB}, {false, 256, 3500 * kMiB, 2000 * kMiB}, true),
              "post_bank_needs_resize split: rank 0 short triggers lockstep resize on both ranks");
        check(split_two({false, 256, 1400 * kMiB, 2000 * kMiB}, {false, 256, 1500 * kMiB, 2000 * kMiB}, true),
              "post_bank_needs_resize split: both ranks short triggers lockstep resize on both ranks");
        check(split_two({true, 162, 1500 * kMiB, 2000 * kMiB}, {false, 256, 3500 * kMiB, 2000 * kMiB}, false),
              "post_bank_needs_resize split: small_card rank + ok discrete rank -> neither resizes");
        check(split_two({false, 1, 1500 * kMiB, 2000 * kMiB}, {false, 256, 3500 * kMiB, 2000 * kMiB}, false),
              "post_bank_needs_resize split: 1-slot rank + ok discrete rank -> neither resizes");
        check(split_two({true, 162, 3500 * kMiB, 2000 * kMiB}, {false, 256, 1500 * kMiB, 2000 * kMiB}, true),
              "post_bank_needs_resize split: small_card rank + short discrete rank -> both resize");
        check(split_two({false, 1, 3500 * kMiB, 2000 * kMiB}, {false, 256, 1500 * kMiB, 2000 * kMiB}, true),
              "post_bank_needs_resize split: 1-slot rank + short discrete rank -> both resize");
    }

    // The shared QSA scratch: one size for every chat turn of up to 64 new rows, so a 36-row turn after a 34-row one keeps it.
    {
        const size_t room = 512 * kMiB;
        check(qsa_scratch_rows(1, 140000, room) == 16 && qsa_scratch_rows(16, 140000, room) == 16, "decode steps: 16 rows");
        check(qsa_scratch_rows(34, 140000, room) >= 36 && qsa_scratch_rows(17, 140000, room) == 64 && qsa_scratch_rows(64, 140000, room) == 64,
              "a turn's step: 64 rows, the next turn does not build it again");
        check(qsa_scratch_rows(65, 140000, room) == 65 && qsa_scratch_rows(2048, 140000, room) == 2048, "a prompt block: its own rows");
        check(qsa_scratch_rows(34, 140000, 200 * kMiB) == 34, "a nearly full card: only what the step needs");
        const size_t full = 256 * kMiB + 64 * qsa_scratch_row_bytes(1 << 20);
        check(qsa_scratch_rows(34, 1 << 20, full) == 64 && qsa_scratch_rows(34, 1 << 20, full - 1) == 34, "1M context: the 256 MB reserve stays free");
    }

    // The only running request, RTX 3090 24 GB, UD-IQ4_XS, --np 4 --context 140000 --kv-unified, every expert resident (server
    // log of 3.8.0): 129120 prompt tokens + 1024 reply tokens, 1872 MB free once the idle slots and buffers went.
    {
        MemShape q4;
        q4.attention_layers = 10; q4.kv_heads = 2; q4.head_dim = 256; q4.index_dim = 128; q4.experts = 256; q4.topk = 10; q4.kv_pos_bytes = 832;
        MemRun run;
        run.context = 140000; run.sequences = 4; run.caching = true; run.kv_unified = true; run.dflash = true;
        const size_t fixed = 94 * kMiB, copies = kKeptStateCopies * fixed, rows = (129120 + 1024 + 64 + 511) / 512 * 512;
        const size_t keep = regrow_keep_bytes(768 * kMiB, context_keep(q4, run).state, run.context, rows);
        const auto short_of = [&](size_t free) { return request_shrink_bytes(q4, run, rows, free, fixed, false); };
        const auto give = [&](size_t free, bool full) { return lone_request_shrink_bytes(free, keep, copies, full, short_of); };
        const size_t logged = 1872 * kMiB, need = sequence_kv_bytes(q4, int(rows)) + fixed + context_keep(q4, run).reserve;

        check(keep - logged >= 112 * kMiB && keep - logged < 113 * kMiB, "the logged case: the regrow cushion lacks 112 MB");
        check(short_of(logged) == 0, "the logged case: the request itself fits");
        check(give(logged, true) == 0, "every expert resident and the request fits: no slot is given back (got " +
              std::to_string(give(logged, true) / kMiB) + " MB)");
        check(give(logged, false) == keep - logged, "partial banks, a small card or host K/V: the cushion as before");

        // Really short: the whole cushion at once, so the same request does not shrink and grow again.
        check(short_of(1200 * kMiB) > 0 && give(1200 * kMiB, true) == keep - 1200 * kMiB, "a request that does not fit makes the room regrow keeps");
        check(give(0, true) == keep && give(0, false) == keep, "nothing free: the whole keep");
        // Room for the request but not for the kept copies of its state: still counted as short.
        check(give(need + copies, true) == 0 && give(need + copies - 1, true) == keep - (need + copies - 1),
              "the kept state copies need room too");
        // A desktop on the same card takes 100 MB: decided on what is really free.
        check(give(logged - 100 * kMiB, true) == keep - (logged - 100 * kMiB), "100 MB less free: slots are given back");
        // The cushion can be smaller than the shortfall (a card whose state size is not known yet): the shortfall wins.
        check(lone_request_shrink_bytes(1200 * kMiB, 0, copies, true, short_of) == short_of(1200 * kMiB), "never less than the shortfall");
    }

    // Pinning the per-layer token embedding for the GPU is optional; what requests need comes first.
    {
        const size_t GiB = size_t(1) << 30, tqxm = 20790 * kMiB, iq4 = 10950 * kMiB;  // 21.8 GB (Q8_0) and 11.5 GB (IQ4_NL)
        MemShape shape;
        shape.attention_layers = 10; shape.kv_heads = 2; shape.head_dim = 256; shape.index_dim = 128; shape.experts = 256; shape.topk = 10;
        const auto pins = [&](size_t table, size_t ram, size_t available, int chats, int context, bool kv_host, size_t kv_pos, bool unified) {
            MemShape s = shape; s.kv_pos_bytes = kv_pos;
            MemRun r; r.context = context; r.sequences = size_t(chats); r.kv_host = kv_host; r.caching = true;
            return optional_pin_fits(table, available, host_keep_for_requests(s, r, unified, 2048, 173 * kMiB, park_reserve_bytes(unified, ram)));
        };
        // (a) GB10, 121 GB, --np 4 --context 4194304 --kv qsa-q8q4 (832 bytes a position, K/V on the device). 3.8.0 copied the
        // table from 32 GiB beside it on, so the pin, which copies nothing, must hold from there on too
        check(pins(iq4, 121 * GiB, iq4 + 32 * GiB, 4, 1048576, false, 832, true), "GB10, 4 chats of 1M: the table stays on the GPU");
        // (b) V100 16 GB, 64 GB RAM: available after the load (server log)
        const size_t ram64 = 62 * GiB, free64 = 44575 * kMiB;
        check(pins(tqxm, ram64, free64, 1, 65536, true, 0, false) && pins(tqxm, ram64, free64, 4, 65536, true, 0, false),
              "64 GB RAM: the table is pinned beside 1 or 4 chats of 64K");
        // (c) 32 GB RAM: never beside packed experts, as before
        for (size_t available : {8 * GiB, 14 * GiB, 24 * GiB})
            check(!pins(tqxm, 31 * GiB, available, 1, 65536, true, 0, false), "32 GB RAM: not pinned beside packed experts");
        // (d) too little RAM: K/V that really lives on the host, other programs, a GB10 that is nearly full
        check(!pins(tqxm, ram64, free64, 4, 262144, true, 0, false), "64 GB RAM, 4 chats of 256K: their 25 GB on the host come first");
        check(!pins(tqxm, ram64, free64 - 13 * GiB, 1, 65536, true, 0, false), "64 GB RAM with 13 GB more in use by other programs");
        check(!pins(iq4, 121 * GiB, iq4 + 24 * GiB, 4, 1048576, false, 832, true), "GB10 with 24 GB left beside the table");
        check(!optional_pin_fits(100 * GiB, 50 * GiB, 0) && optional_pin_fits(50 * GiB, 50 * GiB, 0), "a table larger than what is available");
        // #628: warning formatting uses binary MiB/GiB, avoids gate.sh's "skip" word match, handles unwarmed PLE, and keeps exact fit boundaries.
        const auto has_gate_skip_word = [](const std::string & s) {
            const auto is_word_or_path = [](unsigned char c) {
                return std::isalnum(c) || c == '_' || c == '/' || c == '-';
            };
            std::string lo = s;
            for (char & c : lo) c = char(std::tolower(static_cast<unsigned char>(c)));
            for (const char * w : {"skipping", "skipped", "skips", "skip"}) {
                const size_t len = std::strlen(w);
                size_t pos = 0;
                while ((pos = lo.find(w, pos)) != std::string::npos) {
                    const bool left_ok = pos == 0 || !is_word_or_path(static_cast<unsigned char>(lo[pos - 1]));
                    const bool right_ok = pos + len == lo.size() || !is_word_or_path(static_cast<unsigned char>(lo[pos + len]));
                    if (left_ok && right_ok) return true;
                    pos += len;
                }
            }
            return false;
        };
        check(has_gate_skip_word("gpu mapping skipped") && !has_gate_skip_word("not mapped to GPU"),
              "#628: gate.sh skip-word matcher catches 'skipped' and accepts 'not mapped to GPU'");
        const std::string ple_warn = format_gpu_table_skip_warning(
            "PLE", 21800000000ULL, 55000000000ULL, 38000000000ULL,
            "using host gather (~35-40% slower decode)", "avail");
        check(!optional_pin_fits(21800000000ULL, 55000000000ULL, 38000000000ULL) &&
                  ple_warn == "tqllm: warning: PLE not mapped to GPU (20.3 GiB table, 51.2 GiB avail, 35.4 GiB kept); "
                              "using host gather (~35-40% slower decode)\n" &&
                  !has_gate_skip_word(ple_warn),
              "#628: PLE warning formats binary GiB values, avoids 'skip', and ends with newline");
        const std::string embd_warn = format_gpu_table_skip_warning(
            "token_embd", 424 * kMiB, 1152 * kMiB, 1024 * kMiB, "using host lookup", "free");
        check(embd_warn == "tqllm: warning: token_embd not mapped to GPU (424 MiB table, 1.1 GiB free, 1.0 GiB kept); "
                           "using host lookup\n" &&
                  !has_gate_skip_word(embd_warn),
              "#628: token_embd warning formats binary MiB/GiB values matching release_gpu_embd_if_loaded");
        const std::string boundary_warn = format_gpu_table_skip_warning(
            "tbl", GiB - 1, GiB, 0ULL, "using host lookup");
        check(boundary_warn == "tqllm: warning: tbl not mapped to GPU (1024 MiB table, 1.0 GiB avail, 0 MiB kept); "
                               "using host lookup\n" &&
                  !has_gate_skip_word(boundary_warn),
              "#628: warning switches from MiB to GiB at 1 GiB and defaults mem label to avail");
        const std::string null_warn = format_gpu_table_skip_warning(nullptr, 0ULL, 0ULL, 0ULL, "", nullptr);
        check(null_warn == "tqllm: warning: table not mapped to GPU (0 MiB table, 0 MiB avail, 0 MiB kept); "
                           "using host fallback\n" &&
                  !has_gate_skip_word(null_warn),
              "#628: warning handles null and empty strings safely");
        const std::string unwarmed_warn = format_gpu_table_unwarmed_warning(
            "PLE", 21800000000ULL, 30000000000ULL, "using host gather (~35-40% slower decode)");
        check(unwarmed_warn == "tqllm: warning: PLE not mapped to GPU (20.3 GiB table not warmed in RAM, 27.9 GiB avail); "
                               "using host gather (~35-40% slower decode)\n" &&
                  !has_gate_skip_word(unwarmed_warn),
              "#628: unwarmed PLE warning formats binary GiB values and avoids 'skip'");
        const std::string unwarmed_null = format_gpu_table_unwarmed_warning(nullptr, 424 * kMiB, 0ULL, "");
        check(unwarmed_null == "tqllm: warning: table not mapped to GPU (424 MiB table not warmed in RAM, 0 MiB avail); "
                               "using host fallback\n" &&
                  !has_gate_skip_word(unwarmed_null),
              "#628: unwarmed warning handles null and empty strings safely");
        check(!optional_pin_fits(1000ULL, 1499ULL, 500ULL) && optional_pin_fits(1000ULL, 1500ULL, 500ULL),
              "#628: optional_pin_fits boundary is exact at avail == table + keep");
    }

    // #592: 16 GB RTX 5080, Qwen4-35B-A3B, --turn-chunks exact over 65 messages (87.7K and 45.1K prompts).
    // Old layer-outer sized p2 with full chunk=24576 (missing room by ~152 MB at 87.7K -> chunk-by-chunk 64 passes),
    // wrapped plan.host_copies to ~18.4e9 GB when outer (64) > plan.chunks (2 or 4), and checked only group 0's tokens.
    {
        tqllm::PrefillShape q4;
        q4.hidden = 2048; q4.hc = 4; q4.expert_ff = 512; q4.topk = 8;
        q4.experts = 256; q4.layers = 40; q4.expert_block_bytes = 1420 * 1024;
        q4.wide_bf16 = true;
        const int chunk = 24576, block = 2048, attn = 11, attn_heads = 16;
        const size_t arena_prefill = 2600 * kMiB;
        const size_t kv_dev_rows = kv_device_rows(16384, std::max(chunk, 16384));
        const size_t per_token = size_t(q4.hidden) * size_t(q4.hc) * 2;  // BF16 wide rows
        const size_t banks_16gb = 8500 * kMiB;
        const size_t one_pass_bytes = size_t(q4.layers) * size_t(q4.experts) * q4.expert_block_bytes;

        auto make_base = [&](int T, int ctx_cap) {
            tqllm::PrefillTuning tu;
            tu.chunk = chunk; tu.sub = block; tu.stage = 64;
            tu.dense_cache_bytes = 142 * kMiB; tu.mtp_bank_bytes = 528 * kMiB; tu.workspace_bytes = 1024 * kMiB;
            tu.context_bytes = tqllm::prefill_context_bytes(ctx_cap, block, attn, 2, 256, 128, 4, 2048, 832, true, kv_dev_rows) + 320 * kMiB;
            tu.arena_bytes = tqllm::prefill_arena_req(arena_prefill, chunk, std::min(block, T), attn_heads, 64 * kMiB, true, 8);
            return tu;
        };

        // (a) 87.7K / 65 msgs (64 x 1370 + 20-token assistant tail): old plan misses 9644 MB room by 152 MB,
        //     layer_outer_tuning sizes buffers to max_span=1370 so all 64 chunks fit in 1 group (1 pass, ~14.9 GB).
        std::vector<std::pair<int, int>> s87;
        for (int i = 0; i < 64; ++i) s87.push_back({i * 1370, (i + 1) * 1370});
        s87.push_back({64 * 1370, 64 * 1370 + 20});
        const int T87 = 87700, n87 = layer_outer_chunks(s87, 64 * 1370), max87 = layer_outer_max_span(s87);
        const auto tu87 = make_base(T87, 98304);
        tqllm::PrefillTuning old87 = tu87; old87.stage = q4.experts;
        const size_t p2_old_need_87 = tqllm::prefill_plan(q4, old87, T87, 0).need;
        const size_t room_87 = p2_old_need_87 + size_t(s87[1].second - s87[0].first) * per_token - 152 * kMiB;
        const size_t free_b_87 = std::max(room_87, banks_16gb) - banks_16gb;
        const auto old_win_87 = tqllm::largest_prefill_window(n87, 1, [&](int k) {
            return p2_old_need_87 + layer_outer_group_tokens(s87, n87, k) * per_token <= room_87 ? std::optional(k) : std::nullopt;
        });
        check(!old_win_87.has_value(), "#592 87.7K/65msg: unshrunk chunk=24576 tuning misses room by 152 MB (g=1 fallback)");

        const auto t2_87 = tqllm::layer_outer_tuning(q4, tu87, q4.experts, max87, block, arena_prefill, attn_heads, true, 8);
        check(t2_87.context_bytes == tu87.context_bytes && t2_87.dense_cache_bytes == tu87.dense_cache_bytes &&
              t2_87.policy.piece_tokens == max87 && t2_87.stage == q4.experts,
              "#592 87.7K/65msg: layer_outer_tuning sets piece_tokens=max_span and preserves context/dense_cache");
        auto p2_87 = tqllm::prefill_plan(q4, t2_87, T87, free_b_87);
        const auto new_win_87 = tqllm::largest_prefill_window(n87, 1, [&](int k) {
            return p2_87.need + layer_outer_group_tokens(s87, n87, k) * per_token <= room_87 ? std::optional(k) : std::nullopt;
        });
        check(new_win_87.value_or(1) == 64 && p2_87.chunk.tokens == size_t(max87),
              "#592 87.7K/65msg: layer_outer_tuning fits all 64 chunks in one outer group (g=64)");
        const size_t passes_87 = layer_outer_stream_passes(s87, n87, new_win_87.value_or(1));
        const size_t stream_87 = p2_87.host_copies / size_t(std::max(1, p2_87.chunks)) * passes_87;
        check(passes_87 == 1 && stream_87 == one_pass_bytes && stream_87 < 20ULL * 1000 * 1000 * 1000,
              "#592 87.7K/65msg: stream pass count is 1 (~14.9 GB, never wraps to 18.4e9 GB)");
        // count_short_chunk_scratch with plan.chunk.tokens must not re-bloat arena_req (old min(T, chunk) did!)
        size_t arena_87 = std::max(t2_87.arena_bytes, tqllm::prefill_arena_bytes(std::max(256, max87)));
        const size_t arena_before = arena_87, need_before = p2_87.need;
        tqllm::count_short_chunk_scratch(p2_87, arena_87, q4, int(p2_87.chunk.tokens), free_b_87, room_87);
        check(arena_87 == arena_before && p2_87.need == need_before,
              "#592 87.7K/65msg: count_short_chunk_scratch(plan.chunk.tokens) does not re-bloat shrunk arena");
        auto p2_bloat = p2_87; size_t arena_bloat = arena_before;
        tqllm::count_short_chunk_scratch(p2_bloat, arena_bloat, q4, std::min(T87, chunk), free_b_87, room_87);
        check(arena_bloat > arena_before, "#592 87.7K/65msg: old min(T, chunk) would have re-bloated arena_req");
        // Full-chunk max_span leaves piece_tokens and arena_bytes untouched
        const auto t2_full = tqllm::layer_outer_tuning(q4, tu87, q4.experts, chunk, block, arena_prefill, attn_heads, true, 8);
        check(t2_full.policy.piece_tokens == 0 && t2_full.arena_bytes == tu87.arena_bytes && t2_full.stage == q4.experts,
              "#592: layer_outer_tuning with max_span >= chunk preserves piece_tokens and arena_bytes");

        // (b) 45.1K / 65 msgs (64 x 704 + 44-token tail): fits all 64 in 1 pass, no wrap when outer(64) > plan.chunks(2).
        std::vector<std::pair<int, int>> s45;
        for (int i = 0; i < 64; ++i) s45.push_back({i * 704, (i + 1) * 704});
        s45.push_back({64 * 704, 64 * 704 + 44});
        const int T45 = 45100, n45 = layer_outer_chunks(s45, 64 * 704), max45 = layer_outer_max_span(s45);
        const auto tu45 = make_base(T45, 65536);
        const auto t2_45 = tqllm::layer_outer_tuning(q4, tu45, q4.experts, max45, block, arena_prefill, attn_heads, true, 8);
        const auto p2_45 = tqllm::prefill_plan(q4, t2_45, T45, free_b_87);
        const auto win_45 = tqllm::largest_prefill_window(n45, 1, [&](int k) {
            return p2_45.need + layer_outer_group_tokens(s45, n45, k) * per_token <= room_87 ? std::optional(k) : std::nullopt;
        });
        check(p2_45.chunks == 2 && n45 == 64 && win_45.value_or(1) == 64 &&
              layer_outer_stream_passes(s45, n45, win_45.value_or(1)) == 1 &&
              layer_outer_stream_passes(s45, 0, 1) == 64,
              "#592 45.1K/65msg: fits g=64 (1 pass) with no unsigned wrap, chunk-by-chunk counts 64 LM passes");

        // (c) Uneven spans: short messages in group 0, long messages in group 1 (latent multi-group OOM guard).
        const std::vector<std::pair<int, int>> uneven{{0, 500}, {500, 1000}, {1000, 14000}, {14000, 27000}};
        const int max_u = layer_outer_max_span(uneven);
        const auto t2_u = tqllm::layer_outer_tuning(q4, tu45, q4.experts, max_u, block, arena_prefill, attn_heads, true, 8);
        const auto p2_u = tqllm::prefill_plan(q4, t2_u, 27000, 0);
        // Tight room: covers group 0 of 1000 tokens (k=2), rejects k=3 (14000) and rejects group 1 of 26000 (k=2)
        const size_t room_tight = p2_u.need + 13500 * per_token;
        const auto old_u = tqllm::largest_prefill_window(4, 1, [&](int k) {
            return p2_u.need + size_t(uneven[size_t(k) - 1].second - uneven[0].first) * per_token <= room_tight ? std::optional(k) : std::nullopt;
        });
        const auto new_u = tqllm::largest_prefill_window(4, 1, [&](int k) {
            return p2_u.need + layer_outer_group_tokens(uneven, 4, k) * per_token <= room_tight ? std::optional(k) : std::nullopt;
        });
        check(old_u.value_or(1) == 2 && !new_u.has_value(),
              "#592 uneven spans: old group-0 check falsely approved g=2 (OOM on group 1), new check rejects it");
        // 6 spans (500, 500, 5000, 5000, 5000, 5000): g=2 fits all 3 groups (max 10K <= 10.5K) while g=3..6 overflow
        const std::vector<std::pair<int, int>> six{{0, 500}, {500, 1000}, {1000, 6000}, {6000, 11000}, {11000, 16000}, {16000, 21000}};
        const size_t room_six = p2_u.need + 10500 * per_token;
        const auto old_six = tqllm::largest_prefill_window(6, 1, [&](int k) {
            return p2_u.need + size_t(six[size_t(k) - 1].second - six[0].first) * per_token <= room_six ? std::optional(k) : std::nullopt;
        });
        const auto win_six = tqllm::largest_prefill_window(6, 1, [&](int k) {
            return p2_u.need + layer_outer_group_tokens(six, 6, k) * per_token <= room_six ? std::optional(k) : std::nullopt;
        });
        check(old_six.value_or(1) == 3 && win_six.value_or(1) == 2 && layer_outer_stream_passes(six, 6, 2) == 3,
              "#592 uneven 6-span multi-group: old picked g=3 (group 1 OOM 15K), new picks g=2 (max 10K) -> 3 passes");

        // (d) PR #595 review Bug 1: single-message / warm turn split across >=5 grid chunks must NOT hint --turn-chunks fast.
        {
            const std::vector<int> single_msg_starts{65536};  // one 65K user message + <|im_start|>assistant\n
            const int P_single = 65540, ch_single = 16384;
            int nchunks = 0;
            for (int b = 0, e; b < P_single; b = e) { e = turn_chunk_end(single_msg_starts, b, P_single, ch_single); ++nchunks; }
            check(nchunks == 5 && turn_unread_splits(single_msg_starts, 0) == 1 &&
                  tqllm::turn_fast_hint_worth_noting(true, size_t(std::max(0, nchunks - 1)), size_t(P_single)) &&
                  !tqllm::turn_fast_hint_worth_noting(true, turn_unread_splits(single_msg_starts, 0), size_t(P_single)),
                  "#595 bug 1: cold 65K single-message prompt (5 chunks, 1 split) suppresses --turn-chunks fast hint");
            const std::vector<int> warm_starts{1024, 66560};
            int nchunks_warm = 0;
            for (int b = 1024, e; b < 66564; b = e) { e = turn_chunk_end(warm_starts, b, 66564, ch_single); ++nchunks_warm; }
            check(nchunks_warm == 5 && turn_unread_splits(warm_starts, 1024) == 1 &&
                  !tqllm::turn_fast_hint_worth_noting(true, turn_unread_splits(warm_starts, 1024), 65540),
                  "#595 bug 1: warm single-message turn across 5 chunks suppresses --turn-chunks fast hint");
            const std::vector<int> multi_starts{1370, 2740, 4110, 5480, 9000};
            check(turn_unread_splits(multi_starts, 0) == 5 &&
                  tqllm::turn_fast_hint_worth_noting(true, turn_unread_splits(multi_starts, 0), 9004),
                  "#595 bug 1: cold multi-message prompt (>=4 splits, >=8192 tokens) keeps --turn-chunks fast hint");
        }

        // (e) PR #595 review Bug 2: host_tier() layer-outer groups must never cross gsnap.
        {
            // Last user message > grid (24576) with >= kTurnShort remainder before snap (28000)
            const std::vector<std::pair<int, int>> sp_gsnap{{0, 8192}, {8192, 16384}, {16384, 24576}, {24576, 28000}, {28000, 28020}};
            const int lim_inner = layer_outer_limit(28000, 24576, 0);
            const int n_old = layer_outer_chunks(sp_gsnap, 28000), n_new = layer_outer_chunks(sp_gsnap, lim_inner);
            check(lim_inner == 24576 && n_old == 4 && n_new == 3 && sp_gsnap[size_t(n_new) - 1].second == 24576,
                  "#595 bug 2: gsnap before snap caps layer_outer_chunks at gsnap so no group crosses it");
            // Single long chat message (snap == 0, gsnap > P0)
            const std::vector<std::pair<int, int>> sp_single{{0, 16384}, {16384, 32768}, {32768, 40000}};
            const int lim_single = layer_outer_limit(0, 32768, 0);
            check(lim_single == 32768 && layer_outer_chunks(sp_single, lim_single) == 2 &&
                  sp_single[size_t(layer_outer_chunks(sp_single, lim_single)) - 1].second == 32768,
                  "#595 bug 2: snap == 0 with gsnap > P0 caps layer_outer_chunks at gsnap");
            // Resumed at gsnap (gsnap == P0): keep snap limit; defensive gsnap >= snap > 0 also keeps snap
            check(layer_outer_limit(65000, 16384, 16384) == 65000 && layer_outer_limit(24576, 28000, 0) == 24576 &&
                  layer_outer_limit(24576, 0, 0) == 24576,
                  "#595 bug 2: gsnap == P0 or gsnap == 0 or gsnap >= snap preserves snap");
        }

        // (f) PR #595 review Bug 4: apply_layer_outer_group updates trunk_peak so ledger_resident_credit keeps ctx cap.
        {
            const size_t group_bytes = layer_outer_group_tokens(s87, n87, 64) * per_token;
            const size_t ctx_before = p2_87.need - std::max(p2_87.trunk_peak, p2_87.catchup_peak);
            tqllm::PrefillPlan old_pl = p2_87;
            old_pl.need += group_bytes;  // old buggy update: peak stayed unchanged, inflating need - peak
            tqllm::PrefillPlan new_pl = p2_87;
            tqllm::apply_layer_outer_group(new_pl, group_bytes, free_b_87);
            const size_t kv_res = 924 * kMiB, idx_res = 198 * kMiB;
            const size_t over_kv = ctx_before + 500 * kMiB;  // e.g. quantized trunk KV beside BF16 MTP KV > ctx_before
            const size_t old_credit = ledger_resident_credit(false, over_kv, idx_res, old_pl.need, std::max(old_pl.trunk_peak, old_pl.catchup_peak));
            const size_t new_credit = ledger_resident_credit(false, over_kv, idx_res, new_pl.need, std::max(new_pl.trunk_peak, new_pl.catchup_peak));
            check(new_pl.need - std::max(new_pl.trunk_peak, new_pl.catchup_peak) == ctx_before &&
                  new_pl.trunk_peak == p2_87.trunk_peak + group_bytes &&
                  old_credit > ctx_before && new_credit == ctx_before,
                  "#595 bug 4: apply_layer_outer_group preserves need - max(trunk, catchup) == ctx_bytes");
            check(ledger_resident_credit(false, kv_res, idx_res, new_pl.need, std::max(new_pl.trunk_peak, new_pl.catchup_peak)) ==
                  std::min(kv_res + idx_res, ctx_before),
                  "#595 bug 4: ordinary resumed K/V + indexer credit capped at ctx_bytes");
            // When catchup_peak > trunk_peak, adding group_bytes raises need only by the excess over catchup_peak
            tqllm::PrefillPlan cp_pl; cp_pl.trunk_peak = 100 * kMiB; cp_pl.catchup_peak = 500 * kMiB; cp_pl.need = 700 * kMiB;
            tqllm::apply_layer_outer_group(cp_pl, 600 * kMiB, 300 * kMiB);
            check(cp_pl.trunk_peak == 700 * kMiB && cp_pl.need == 900 * kMiB && cp_pl.release == 600 * kMiB &&
                  cp_pl.need - std::max(cp_pl.trunk_peak, cp_pl.catchup_peak) == 200 * kMiB,
                  "#595 bug 4: catchup_peak > trunk_peak branch preserves ctx_bytes and updates release");
            // Hoisted arena_req reuse: plan.chunk.arena equals max(t2.arena_bytes, prefill_arena_bytes(max(256, max_span)))
            check(p2_87.chunk.arena == std::max(t2_87.arena_bytes, tqllm::prefill_arena_bytes(std::max(256, max87))),
                  "#595 bug 4: p2.chunk.arena matches arena_req when arena_now == 0");
        }
    }

    std::printf("memory plan: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
