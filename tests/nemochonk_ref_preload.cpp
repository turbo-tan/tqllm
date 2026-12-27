// Background full-bank expert preloading tests for NemoChonk (#362):
// verifies 1-GPU and 2-GPU (--split layer) exact greedy parity before, during, and after preload,
// deterministic worker-thread preemption mid-load, MTP + MXFP4 dedup parity (n=12/16/17), cached-prefix
// long prompts, prefill_state() cancellation, tight-VRAM BankReturn::Later non-spin & recovery, and
// asymmetric 2-GPU long-prompt catch-up (rank 0 bankless). Part of test-nemochonk-cuda-parity (CUDA only).
#include "nemochonk_test_util.hpp"

#include "device_cap.h"
#include "device_caps.hpp"
#include "nemochonk_cuda.hpp"
#include "nemochonk_cuda_impl.hpp"
#include "prefill_observer.hpp"
#include "tqllm/model.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace nemochonk_test {
namespace {

namespace fs = std::filesystem;

// Builds a compact 128-aligned EXL3 HF folder ("M*E*E": blk.0 GDP, blk.1 DSA+MoE, blk.2 DSA+MoE)
// with E = 48 > kNemoChonkPreloadBatch (32) so each full-VRAM MoE layer takes 2 preload slices,
// plus a sibling MXFP4 MTP sidecar GGUF (blk.3) exercising both EXL3 and MXFP4 MTP parity.
fs::path build_exl3_preload_fixture(const fs::path & dir) {
    const fs::path out_dir = dir / "nemochonk_exl3_preload_hf";
    fs::remove_all(out_dir);
    fs::create_directories(out_dir);

    constexpr int nh = 4, Fd = 512, L = 128, Fe = 256, E = 48;
    Exl3HfBuilder xb;
    xb.K = 4;
    xb.max_pos = 1024;
    xb.rng.state = 0x2468ACE13579BDF0ull;
    xb.write_config(out_dir, "M*E*E", Fd, L, Fe, E, nh);

    SafeWriter sw;
    xb.add_globals(sw);
    xb.add_gdp(sw, 0);
    // Layers 1 and 3 (Megatron indices for "*E*E" after "M" at 0): DSA + MoE (E = 48 -> 2 preload slices per layer)
    for (int ml : {1, 3}) xb.add_dsa_moe(sw, ml, nh, L, Fe, E);
    sw.write(out_dir / "model.safetensors");

    xb.write_mtp_sidecar(out_dir / "NemoChonk-Preload-MTP.gguf", 3, xb.D, nh, L, Fe, E);
    return out_dir;
}

std::vector<uint32_t> make_prompt(size_t n, uint32_t seed_mul = 7u, uint32_t vocab = 128u) {
    std::vector<uint32_t> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = uint32_t(3u + (i * seed_mul) % (vocab - 3u));
    return p;
}

int drain_all(tqllm::Model & m) {
    int steps = 0;
    while (m.idle_pending()) {
        m.drain_idle();
        ++steps;
        CHECK(steps < 64);
    }
    return steps;
}

int drain_all_engine(tqllm::Engine & e) {
    int steps = 0;
    while (e.idle_pending()) {
        e.drain_idle();
        ++steps;
        CHECK(steps < 64);
    }
    return steps;
}

}  // namespace

void run_nemochonk_preload_tests(const fs::path & dir, const fs::path & mxfp4_hf_dir) {
    using namespace tqllm;
    const fs::path exl3_dir = build_exl3_preload_fixture(dir);
    const auto p4 = make_prompt(4, 3u);
    const auto p12 = make_prompt(12, 7u);    // exercises n in [9, 16] kernel-alignment boundary
    const auto p16 = make_prompt(16, 5u);    // exercises n == kNemoChonkCpuSmallMax
    const auto p17 = make_prompt(17, 9u);    // exercises n == kNemoChonkCpuSmallMax + 1 (GEMM boundary)
    const auto p20 = make_prompt(20, 11u);   // exercises n > 16 GEMM path
    const auto p512 = make_prompt(512, 13u); // exercises >= 512 long-prompt parallel catch-up

    EngineOptions o1;
    o1.fit = false;
    o1.fit_target_mb = 64;
    o1.no_mtp = true;

    EngineOptions o1_mtp = o1;
    o1_mtp.no_mtp = false;

    // 1. 1-GPU (no-MTP): after (100% preloaded) vs before (0%) vs during (mid-preload) greedy parity.
    Model m_after(exl3_dir.string(), "", 640, 1, o1);
    m_after.set_ignore_eos(true);
    CHECK(m_after.idle_pending());
    const int full_steps = drain_all(m_after);
    CHECK(full_steps == 4 && !m_after.idle_pending());  // 2 MoE layers x 2 slices (32 + 16)
    const auto ref12 = m_after.generate_spec(p12, 10, -1, nullptr);
    const auto ref16 = m_after.generate_spec(p16, 6, -1, nullptr);
    const auto ref17 = m_after.generate_spec(p17, 6, -1, nullptr);
    const auto ref20 = m_after.generate_spec(p20, 10, -1, nullptr);
    const auto ref64 = m_after.generate_spec(p12, 64, -1, nullptr);
    const auto ref4_64 = m_after.generate_spec(p4, 64, -1, nullptr);
    const auto ref512 = m_after.generate_spec(p512, 4, -1, nullptr);
    CHECK(ref12.size() == 10u && ref20.size() == 10u && ref64.size() == 64u &&
          ref4_64.size() == 64u && ref512.size() == 4u);

    // Before preload (0%): immediate request on startup, then drain remaining slices cleanly.
    {
        Model m_before(exl3_dir.string(), "", 640, 1, o1);
        m_before.set_ignore_eos(true);
        CHECK(m_before.idle_pending());
        CHECK(m_before.generate_spec(p12, 10, -1, nullptr) == ref12);
        CHECK(m_before.generate_spec(p16, 6, -1, nullptr) == ref16);
        CHECK(m_before.generate_spec(p17, 6, -1, nullptr) == ref17);
        CHECK(m_before.generate_spec(p20, 10, -1, nullptr) == ref20);
        (void) drain_all(m_before);
        CHECK(!m_before.idle_pending());
        CHECK(m_before.generate_spec(p12, 10, -1, nullptr) == ref12);
    }

    // Longer answer (>= 16 tokens) on a cold model advances and completes background preload during decode (#421 bullet 1).
    {
        Model m_long_dec(exl3_dir.string(), "", 640, 1, o1);
        m_long_dec.set_ignore_eos(true);
        CHECK(m_long_dec.idle_pending());
        CHECK(m_long_dec.generate_spec(p12, 64, -1, nullptr) == ref64);
        CHECK(!m_long_dec.idle_pending());
    }
    {
        Model m_mtp_long_dec(exl3_dir.string(), "", 640, 1, o1_mtp);
        m_mtp_long_dec.set_ignore_eos(true);
        CHECK(m_mtp_long_dec.native_mtp() && m_mtp_long_dec.idle_pending());
        CHECK(m_mtp_long_dec.generate_spec(p12, 64, 3, nullptr) == ref64);
        CHECK(!m_mtp_long_dec.idle_pending());
    }

    // Deterministic cross-thread worker preemption mid-preload (rendezvous after slice 1 -> request -> finish).
    {
        Model m_bg(exl3_dir.string(), "", 640, 1, o1);
        m_bg.set_ignore_eos(true);
        std::mutex gen_mu, sync_mu;
        std::condition_variable cv;
        bool slice1_done = false;
        bool req_done = false;

        std::thread worker([&] {
            {
                std::lock_guard<std::mutex> lk(gen_mu);
                CHECK(m_bg.idle_pending());
                m_bg.drain_idle();  // slice 1 of 4
                CHECK(m_bg.idle_pending());
            }
            {
                std::lock_guard<std::mutex> lk(sync_mu);
                slice1_done = true;
            }
            cv.notify_one();
            {
                std::unique_lock<std::mutex> lk(sync_mu);
                cv.wait(lk, [&] { return req_done; });
            }
            std::lock_guard<std::mutex> lk(gen_mu);
            (void) drain_all(m_bg);
        });

        {
            std::unique_lock<std::mutex> lk(sync_mu);
            cv.wait(lk, [&] { return slice1_done; });
        }
        {
            std::lock_guard<std::mutex> lk(gen_mu);
            CHECK(m_bg.idle_pending());  // strictly proves request preempted mid-preload
            CHECK(m_bg.generate_spec(p12, 10, -1, nullptr) == ref12);
            CHECK(m_bg.generate_spec(p20, 10, -1, nullptr) == ref20);
            CHECK(m_bg.idle_pending());
        }
        {
            std::lock_guard<std::mutex> lk(sync_mu);
            req_done = true;
        }
        cv.notify_one();
        worker.join();
        CHECK(!m_bg.idle_pending());
        CHECK(m_bg.generate_spec(p12, 10, -1, nullptr) == ref12);
    }

    // 1b. MTP-enabled (EXL3 trunk + MXFP4 MTP sidecar): before / during / after parity with drafts=3.
    {
        Model m_mtp_after(exl3_dir.string(), "", 640, 1, o1_mtp);
        m_mtp_after.set_ignore_eos(true);
        CHECK(m_mtp_after.native_mtp() && m_mtp_after.idle_pending());
        const int mtp_steps = drain_all(m_mtp_after);
        CHECK(mtp_steps == 6 && !m_mtp_after.idle_pending());  // 3 MoE layers (2 EXL3 + 1 MXFP4 MTP) x 2 slices
        uint64_t st_after[5] = {};
        const auto ref_mtp12 = m_mtp_after.generate_spec(p12, 10, 3, st_after);
        CHECK(ref_mtp12 == ref12 && st_after[1] > 0);

        Model m_mtp_before(exl3_dir.string(), "", 640, 1, o1_mtp);
        m_mtp_before.set_ignore_eos(true);
        CHECK(m_mtp_before.idle_pending());
        uint64_t st_before[5] = {};
        CHECK(m_mtp_before.generate_spec(p12, 10, 3, st_before) == ref12);
        CHECK(st_before[1] > 0 && m_mtp_before.idle_pending());
        m_mtp_before.drain_idle();  // mid-load
        CHECK(m_mtp_before.idle_pending());
        CHECK(m_mtp_before.generate_spec(p20, 10, 3, nullptr) == ref20);
        (void) drain_all(m_mtp_before);
        CHECK(!m_mtp_before.idle_pending());
        CHECK(m_mtp_before.generate_spec(p12, 10, 3, nullptr) == ref12);
    }

    // 1c. MXFP4 trunk fixture (has_expert_dedup() == true): fresh cold model per length (n=12, 16, 17).
    if (!mxfp4_hf_dir.empty()) {
        const auto mp12 = make_prompt(12, 5u, uint32_t(TinyDims::vocab));
        const auto mp16 = make_prompt(16, 7u, uint32_t(TinyDims::vocab));
        const auto mp17 = make_prompt(17, 11u, uint32_t(TinyDims::vocab));
        Model mx_after(mxfp4_hf_dir.string(), "", 128, 1, o1_mtp);
        mx_after.set_ignore_eos(true);
        CHECK(mx_after.idle_pending());
        (void) drain_all(mx_after);
        const auto mref12 = mx_after.generate_spec(mp12, 6, 3, nullptr);
        const auto mref16 = mx_after.generate_spec(mp16, 6, 3, nullptr);
        const auto mref17 = mx_after.generate_spec(mp17, 6, 3, nullptr);

        for (const auto & [pr, ref] : std::vector<std::pair<std::vector<uint32_t>, std::vector<uint32_t>>>{
                 {mp12, mref12}, {mp16, mref16}, {mp17, mref17}}) {
            Model mx_cold(mxfp4_hf_dir.string(), "", 128, 1, o1_mtp);
            mx_cold.set_ignore_eos(true);
            CHECK(mx_cold.idle_pending());
            CHECK(mx_cold.generate_spec(pr, 6, 3, nullptr) == ref);
            (void) drain_all(mx_cold);
            CHECK(!mx_cold.idle_pending());
            CHECK(mx_cold.generate_spec(pr, 6, 3, nullptr) == ref);
        }
    }

    // 2. Early long prompt (>= 512 new tokens) finishes preload before chunk 0; cached-prefix suffix (< 512 new) does not.
    {
        Model m_long(exl3_dir.string(), "", 640, 1, o1);
        m_long.set_ignore_eos(true);
        CHECK(m_long.idle_pending());
        CHECK(m_long.generate_spec(p512, 4, -1, nullptr) == ref512);
        CHECK(!m_long.idle_pending());
    }
    {
        // First run a 500-token prefix (< 512 -> stays on demand, preload remains pending), then extend to 512 tokens
        // (total == 512, uncached suffix == 12 < 512 -> must NOT force full catch-up yet match greedy output).
        Model m_cached(exl3_dir.string(), "", 640, 1, o1);
        m_cached.set_ignore_eos(true);
        const std::vector<uint32_t> p500(p512.begin(), p512.begin() + 500);
        CHECK(m_cached.idle_pending());
        (void) m_cached.generate_spec(p500, 1, -1, nullptr);
        CHECK(m_cached.idle_pending());
        CHECK(m_cached.generate_spec(p512, 4, -1, nullptr) == ref512);
        CHECK(m_cached.idle_pending());
        (void) drain_all(m_cached);
        CHECK(!m_cached.idle_pending());
    }

    // 3. Low-level engine: decode graphs, prefill_state() cancellation, and tight-VRAM BankReturn::Later non-spin.
    {
        const GgufFile gx = gguf_open(exl3_dir.string());
        const NemoChonkConfig cfg = nemochonk_parse_config(gx);
        auto eng = make_nemochonk_engine(gx, cfg, 640, {0, uint32_t(cfg.n_layer)}, {},
                                         size_t(64) << 20, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/false);
        eng->set_ignore_eos(true);
        nemochonk_fit_host_tier(*eng);
        nemochonk_init_background_preload(*eng);
        CHECK(eng->idle_pending());
        CHECK(!nemochonk_bank_full(*eng, 1) && !nemochonk_bank_full(*eng, 2));

        // 3a. Cancellation during prefill_state() catch-up must leave valid == false (continuation rejected, pos 0 ok).
        (void) eng->step(p12[0], 0, false, nullptr);
        {
            PrefillCancellation cancel([] { return true; });
            bool threw_cancel = false;
            try { (void) eng->prefill_state(p512, 0); } catch (const PrefillCancelled &) { threw_cancel = true; }
            CHECK(threw_cancel && eng->idle_pending());
        }
        {
            bool threw_pos = false;
            try { (void) eng->step(p12[1], 1, false, nullptr); } catch (const std::invalid_argument &) { threw_pos = true; }
            CHECK(threw_pos);
        }
        (void) eng->step(p12[0], 0, false, nullptr);  // restart at pos 0 works cleanly

        // 3b. Draining enables CUDA decode graphs.
        (void) drain_all_engine(*eng);
        CHECK(nemochonk_bank_full(*eng, 1) && nemochonk_bank_full(*eng, 2));
        uint32_t pos = 0;
        for (uint32_t tok : p12) (void) eng->step(tok, pos++, false, nullptr);
        uint32_t cur = p12.back();
        for (int s = 0; s < 6; ++s) cur = eng->step(cur, pos + uint32_t(s), true, nullptr);
        const auto gs = nemochonk_decode_graph_stats(*eng);
        CHECK(gs.captures >= 1u && gs.replays > 0u);

        // 3c. Vision loan + tight VRAM (BankReturn::Later) must NOT keep idle_pending() spinning, and must
        //     recover cleanly to 100% full bank once VRAM frees up.
        auto & nc = dynamic_cast<NemoChonkCuda &>(*eng);
#if defined(__linux__)
        int integrated = 0;
        CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, nc.owner_dev) == cudaSuccess);
        if (!integrated) {
            struct CapGuard { ~CapGuard() noexcept { device_cap::limit(SIZE_MAX); } } cap_guard;
            device_cap::limit(size_t(16) << 20);
            const int lent = nc.lend_device_memory((size_t(16) << 20) + 1u);
            device_cap::limit(SIZE_MAX);
            CHECK(lent > 0 && nc.idle_pending());

            // Under tight VRAM, drain_idle() defers the loan (BankReturn::Later) and clears idle_pending()
            // so server idle loops do not spin.
            device_cap::limit(size_t(64) << 20);
            nc.drain_idle();
            CHECK(!nc.banks().lent().empty() && !nc.idle_pending());
            device_cap::limit(SIZE_MAX);

            // Once VRAM frees up, drain_idle() restores the deferred loan and finishes refilling full banks.
            nc.drain_idle();
            (void) drain_all_engine(nc);
            CHECK(nc.banks().lent().empty());
            CHECK(nemochonk_bank_full(*eng, 1) && nemochonk_bank_full(*eng, 2));

            // 3d. Evicted/unbuilt bank whose dynamic choose_cap() falls below kNemoChonkPreloadBatch (32):
            //     drain_idle() must pause cleanly (available() stays true, no stunted partial bank built),
            //     stay paused if a request finishes without VRAM growing, and automatically retry and complete
            //     full-bank preload after a finished request once free VRAM has grown (with no loan/shrink/KV shrink).
            nc.bank->set_layer_tiers({4, 4});
            nc.bank->release_bank(0);
            nc.bank->unplan_slots(0);
            nc.refresh_preload_state_local(/*reset_cursor=*/true);
            CHECK(nc.local_preload_pending);
            device_cap::limit(size_t(128) << 20);
            nc.drain_idle();
            CHECK(nc.available() && !nc.idle_pending() && nc.preload_paused && !nc.bank->bank_ready(0));
            // Free VRAM has not grown yet: spec_finish() must not clear preload_paused or spin idle_pending().
            (void) nc.spec_finish(nullptr);
            CHECK(nc.preload_paused && !nc.idle_pending());
            // Free VRAM grows (no loan, bank shrink, or KV shrink): a finished request re-arms background preload.
            device_cap::limit(SIZE_MAX);
            (void) nc.generate_spec(p12, 2, -1, nullptr);
            CHECK(!nc.preload_paused && nc.idle_pending());
            (void) drain_all_engine(nc);
            CHECK(!nc.idle_pending());
            CHECK(nemochonk_bank_full(*eng, 1) && nemochonk_bank_full(*eng, 2));
        }
#else
        const int lent = nc.lend_device_memory(device_free_bytes() + (size_t(64) << 20));
        CHECK(lent > 0 && nc.idle_pending());
        nc.return_device_memory();
        (void) drain_all_engine(nc);
        CHECK(nemochonk_bank_full(*eng, 1) && nemochonk_bank_full(*eng, 2));
#endif
    }

    // 3e. Cold full-capacity bank (bank_cap == E) on a rank with an attached smaller HostExpertTier
    //     and scan_bypass == false: single-wave cold prefill touching > class_active_blocks unique experts
    //     must pre-stage in <= tier_wave_cap lots without overflowing HostExpertTier::ensure() and match
    //     preloaded greedy parity.
    {
        int integrated_ht = 0;
        if (cudaDeviceGetAttribute(&integrated_ht, cudaDevAttrIntegrated, 0) == cudaSuccess && !integrated_ht) {
            const fs::path ht_dir = dir / "nemochonk_exl3_preload_ht_hf";
            fs::remove_all(ht_dir);
            fs::create_directories(ht_dir);
            constexpr int ht_nh = 2, ht_L = 512, ht_Fe = 1536, ht_E = 56;
            Exl3HfBuilder hb;
            hb.K = 4;
            hb.max_pos = 256;
            hb.rng.state = 0x55AA33CC11EE7799ull;
            hb.write_config(ht_dir, "M*E*E", 256, ht_L, ht_Fe, ht_E, ht_nh);
            SafeWriter hsw;
            hb.add_globals(hsw);
            hb.add_gdp(hsw, 0);
            // Layer 0 (kh=6) fills to 56/56 while Layer 1 (kh=8) stays partial (54/56, deficit=2):
            // 1 HostTier chunk allocates ~35 blocks to class 0 (>= min_class_blocks=32, < ht_E=56).
            hb.add_dsa_moe(hsw, 1, ht_nh, ht_L, ht_Fe, ht_E, /*exp_kh=*/6);
            hb.add_dsa_moe(hsw, 3, ht_nh, ht_L, ht_Fe, ht_E, /*exp_kh=*/8);
            hsw.write(ht_dir / "model.safetensors");

            GgufFile gh = gguf_open(ht_dir.string());
            const NemoChonkConfig cfg_ht = nemochonk_parse_config(gh);
            auto slot_b_of = [&](const std::string & blk) {
                size_t b = 0;
                for (const char * nm : {"ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                    const auto & t = gh.tensors.at(blk + nm);
                    b += size_t(t.slot_bytes ? t.slot_bytes : t.bytes / uint64_t(ht_E));
                }
                return b;
            };
            const size_t sb0 = slot_b_of("blk.1."), sb1 = slot_b_of("blk.2.");
            const size_t mix_budget = sb0 * size_t(ht_E) + sb1 * 54u;
            const auto p48 = make_prompt(48, 11u);
            auto eng_ref = make_nemochonk_engine(gh, cfg_ht, 128, {0, uint32_t(cfg_ht.n_layer)}, {},
                                                 size_t(192) << 20, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/false);
            eng_ref->set_ignore_eos(true);
            nemochonk_preload_banks(*eng_ref);
            const auto ht_ref48 = eng_ref->generate_spec(p48, 4, -1, nullptr);

            // Auto-attach HostExpertTier (layer 0 has 0 deficit -> smaller class_active_blocks(0) < ht_E=64)
            // and disable scan_bypass so prefill calls HostExpertTier::ensure().
            auto eng_cold = make_nemochonk_engine(gh, cfg_ht, 128, {0, uint32_t(cfg_ht.n_layer)}, {},
                                                  mix_budget, size_t(64) << 20, nullptr, 0,
                                                  /*enable_mtp=*/false);
            eng_cold->set_ignore_eos(true);
            nemochonk_fit_host_tier(*eng_cold);
            nemochonk_init_background_preload(*eng_cold);
            auto & nch = dynamic_cast<NemoChonkCuda &>(*eng_cold);
            CHECK(nch.bank && nch.bank->slots(0) == ht_E && nch.bank->slots(1) < ht_E);
            CHECK(nch.host_tier && nch.host_tier_enabled_in_bank);
            CHECK(nch.host_tier->class_active_blocks(0) < ht_E);
            nch.host_tier_scan_bypass = false;
            CHECK(!nch.bank->bank_ready(0) && nch.idle_pending());
            // Cold 48-token prefill (192 assignments across 64 experts) must pre-stage misses in <= tier_wave_cap lots.
            CHECK(eng_cold->generate_spec(p48, 4, -1, nullptr) == ht_ref48);
            (void) drain_all_engine(*eng_cold);
            CHECK(nemochonk_bank_full(*eng_cold, 1));

            // Cold-drain regression (#608): running drain_idle() cold with an attached HostExpertTier whose
            // class_active_blocks(0) < ht_E must cap preload batch_sz <= class_active_blocks(0) rather than
            // exhausting HostExpertTier::ensure() and calling fail().
            {
                auto eng_drain = make_nemochonk_engine(gh, cfg_ht, 128, {0, uint32_t(cfg_ht.n_layer)}, {},
                                                       mix_budget, size_t(64) << 20, nullptr, 0,
                                                       /*enable_mtp=*/false);
                eng_drain->set_ignore_eos(true);
                nemochonk_fit_host_tier(*eng_drain);
                nemochonk_init_background_preload(*eng_drain);
                auto & ncd = dynamic_cast<NemoChonkCuda &>(*eng_drain);
                CHECK(ncd.bank && ncd.bank->slots(0) == ht_E && ncd.bank->slots(1) < ht_E);
                CHECK(ncd.host_tier && ncd.host_tier_enabled_in_bank);
                CHECK(ncd.pcie_h2d_gbps > 0.0);
                CHECK(ncd.host_tier->class_active_blocks(0) < ht_E);
                CHECK(!ncd.bank->bank_ready(0) && ncd.idle_pending());
                ncd.drain_idle();
                CHECK(ncd.available() && ncd.bank->bank_ready(0));
                (void) drain_all_engine(*eng_drain);
                CHECK(ncd.available() && !ncd.idle_pending());
                CHECK(nemochonk_bank_full(*eng_drain, 1));
                CHECK(eng_drain->generate_spec(p48, 4, -1, nullptr) == ht_ref48);
            }
            fs::remove_all(ht_dir);
        }
    }

    // 3f. Lazy KV (>16K context) + tight device_cap + long first prompt (and mid-answer KV growth):
    //     when KV grows past 16,384 rows before preload finishes and all unbuilt full banks no longer fit
    //     together, cap_unbuilt_to_free() must take the deficit from as few layers as possible so the
    //     remaining layers stay planned-full and finish preloading instead of disqualifying every layer.
#if defined(__linux__)
    {
        int integrated_kv = 0;
        if (cudaDeviceGetAttribute(&integrated_kv, cudaDevAttrIntegrated, 0) == cudaSuccess && !integrated_kv) {
            const fs::path kv_dir = dir / "nemochonk_exl3_preload_kv16k_hf";
            fs::remove_all(kv_dir);
            fs::create_directories(kv_dir);
            constexpr int kv_nh = 2, kv_L = 256, kv_Fe = 512, kv_E = 48;
            Exl3HfBuilder kb;
            kb.K = 4;
            kb.max_pos = 32768;
            kb.rng.state = 0x77119933BB55DD77ull;
            // "M*E*E*E": blk.0 GDP, blk.1..3 DSA+MoE (3 MoE layers, ~6.4 MiB/full bank)
            kb.write_config(kv_dir, "M*E*E*E", 256, kv_L, kv_Fe, kv_E, kv_nh);
            SafeWriter ksw;
            kb.add_globals(ksw);
            kb.add_gdp(ksw, 0);
            for (int ml : {1, 3, 5}) kb.add_dsa_moe(ksw, ml, kv_nh, kv_L, kv_Fe, kv_E, /*exp_kh=*/8);
            ksw.write(kv_dir / "model.safetensors");

            GgufFile gk = gguf_open(kv_dir.string());
            const NemoChonkConfig cfg_kv = nemochonk_parse_config(gk);
            const auto p17k = make_prompt(17000, 19u);
            struct CapGuard { ~CapGuard() noexcept { device_cap::limit(SIZE_MAX); } } cap_guard;

            // (a) Long first prompt (>16,384 tokens) right after startup: layer 0 absorbs the ~20-slot deficit
            //     while layers 1 and 2 stay 48/48 and finish full-bank preload; later short prompt regrows layer 0.
            {
                auto eng_kv = make_nemochonk_engine(gk, cfg_kv, 32768, {0, uint32_t(cfg_kv.n_layer)}, {},
                                                    /*expert_budget=*/0, size_t(64) << 20, nullptr, 0,
                                                    /*enable_mtp=*/false);
                eng_kv->set_ignore_eos(true);
                nemochonk_init_background_preload(*eng_kv);
                auto & nck = dynamic_cast<NemoChonkCuda &>(*eng_kv);
                if (nck.dsa_kv.lazy()) {
                    CHECK(nck.n_local_moe == 3);
                    for (int mi = 0; mi < 3; ++mi) {
                        CHECK(!nck.bank->bank_ready(mi) && nck.bank->slots(mi) == kv_E);
                    }
                    const size_t kv_before = nck.dsa_kv.mapped_bytes();
                    const size_t sb = nck.moe_slot_bytes[0];
                    const size_t total_unbuilt = size_t(3 * kv_E) * sb;
                    const size_t keep = std::max(nck.bank_keep_free, kNemoChonkMinDecodeReserve) +
                                        nck.remaining_lazy_vram_pad();
                    // 20 slots short of all 3 full banks: old expert_layer_slots() spread the deficit across
                    // all 3 layers (41/41/42 -> 0 full layers); water-fill keeps layers 1 and 2 at 48/48.
                    device_cap::limit(keep + total_unbuilt - size_t(20) * sb);
                    const auto out17k = eng_kv->generate_spec(p17k, 2, -1, nullptr);
                    CHECK(out17k.size() == 2u);
                    CHECK(nck.dsa_kv.mapped_bytes() > kv_before);
                    CHECK(nck.bank->slots(0) < kv_E && nck.bank->slots(1) == kv_E && nck.bank->slots(2) == kv_E);
                    CHECK(!nemochonk_bank_full(*eng_kv, 1) &&
                          nemochonk_bank_full(*eng_kv, 2) &&
                          nemochonk_bank_full(*eng_kv, 3));
                    CHECK(nck.bank->stats().bank_drops == 0 && nck.bank->stats().drops_oom == 0);

                    // Lifting VRAM pressure + short prompt shrinks KV back to 16K and regrows layer 0 to full.
                    device_cap::limit(SIZE_MAX);
                    (void) eng_kv->generate_spec(p12, 2, -1, nullptr);
                    CHECK(nck.bank->slots(0) == kv_E && nck.idle_pending());
                    (void) drain_all_engine(nck);
                    CHECK(nemochonk_bank_full(*eng_kv, 1) &&
                          nemochonk_bank_full(*eng_kv, 2) &&
                          nemochonk_bank_full(*eng_kv, 3));
                }
            }

            // (b) KV growth crossing 16,384 rows during an answer (without finish_preload_for_prompt):
            //     background idle_pending() must stay true and drain_idle() must finish the remaining 2 full layers.
            {
                auto eng_kv2 = make_nemochonk_engine(gk, cfg_kv, 32768, {0, uint32_t(cfg_kv.n_layer)}, {},
                                                     /*expert_budget=*/0, size_t(64) << 20, nullptr, 0,
                                                     /*enable_mtp=*/false);
                nemochonk_init_background_preload(*eng_kv2);
                auto & nck2 = dynamic_cast<NemoChonkCuda &>(*eng_kv2);
                if (nck2.dsa_kv.lazy()) {
                    const size_t kv_before = nck2.dsa_kv.mapped_bytes();
                    const size_t sb = nck2.moe_slot_bytes[0];
                    const size_t total_unbuilt = size_t(3 * kv_E) * sb;
                    const size_t keep = std::max(nck2.bank_keep_free, kNemoChonkMinDecodeReserve) +
                                        nck2.remaining_lazy_vram_pad();
                    device_cap::limit(keep + total_unbuilt - size_t(20) * sb);
                    nck2.ensure_kv_mapped(17000);
                    CHECK(nck2.dsa_kv.mapped_bytes() > kv_before);
                    CHECK(nck2.bank->slots(0) < kv_E && nck2.bank->slots(1) == kv_E && nck2.bank->slots(2) == kv_E);
                    CHECK(nck2.idle_pending());
                    (void) drain_all_engine(nck2);
                    CHECK(!nck2.idle_pending());
                    CHECK(!nemochonk_bank_full(*eng_kv2, 1) &&
                          nemochonk_bank_full(*eng_kv2, 2) &&
                          nemochonk_bank_full(*eng_kv2, 3));
                    device_cap::limit(SIZE_MAX);
                }
            }
            fs::remove_all(kv_dir);
        }
    }
#endif

    // 4. 2-GPU --split layer (symmetric and asymmetric) before / during / after + long-prompt catch-up.
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev >= 2 && device_caps(1).mma_m16n8) {
        // 4a. Symmetric split (rank 0: blk 0..1 [1 MoE], rank 1: blk 2 [1 MoE]), each case scoped individually.
        EngineOptions o2_sym = o1;
        o2_sym.split_layers = true;
        o2_sym.split_at = {2};
        {
            Model m2_before(exl3_dir.string(), "", 640, 1, o2_sym);
            m2_before.set_ignore_eos(true);
            CHECK(m2_before.idle_pending());
            CHECK(m2_before.generate_spec(p12, 10, -1, nullptr) == ref12);
            CHECK(m2_before.generate_spec(p20, 10, -1, nullptr) == ref20);
            (void) drain_all(m2_before);
            CHECK(!m2_before.idle_pending());
            CHECK(m2_before.generate_spec(p12, 10, -1, nullptr) == ref12);
        }
        {
            Model m2_during(exl3_dir.string(), "", 640, 1, o2_sym);
            m2_during.set_ignore_eos(true);
            CHECK(m2_during.idle_pending());
            m2_during.drain_idle();  // 1 parallel slice across both ranks -> 1 slice left per rank
            CHECK(m2_during.idle_pending());
            CHECK(m2_during.generate_spec(p12, 10, -1, nullptr) == ref12);
            CHECK(m2_during.generate_spec(p20, 10, -1, nullptr) == ref20);
            (void) drain_all(m2_during);
            CHECK(!m2_during.idle_pending());
            CHECK(m2_during.generate_spec(p12, 10, -1, nullptr) == ref12);
        }
        {
            Model m2_after(exl3_dir.string(), "", 640, 1, o2_sym);
            m2_after.set_ignore_eos(true);
            const int s2 = drain_all(m2_after);
            CHECK(s2 == 2 && !m2_after.idle_pending());  // 1 MoE layer per rank -> 2 parallel slices
            CHECK(m2_after.generate_spec(p12, 10, -1, nullptr) == ref12);
            CHECK(m2_after.generate_spec(p20, 10, -1, nullptr) == ref20);
        }
        {
            Model m2_long_dec(exl3_dir.string(), "", 640, 1, o2_sym);
            m2_long_dec.set_ignore_eos(true);
            CHECK(m2_long_dec.idle_pending());
            CHECK(m2_long_dec.generate_spec(p12, 64, -1, nullptr) == ref64);
            CHECK(!m2_long_dec.idle_pending());
        }
        {
            Model m2_long(exl3_dir.string(), "", 640, 1, o2_sym);
            m2_long.set_ignore_eos(true);
            CHECK(m2_long.idle_pending());
            CHECK(m2_long.generate_spec(p512, 4, -1, nullptr) == ref512);
            CHECK(!m2_long.idle_pending());
        }
        {
            EngineOptions o2_mtp = o2_sym;
            o2_mtp.no_mtp = false;
            Model m2_mtp(exl3_dir.string(), "", 640, 1, o2_mtp);
            m2_mtp.set_ignore_eos(true);
            CHECK(m2_mtp.native_mtp() && m2_mtp.idle_pending());
            CHECK(m2_mtp.generate_spec(p12, 10, 3, nullptr) == ref12);
            m2_mtp.drain_idle();
            CHECK(m2_mtp.generate_spec(p20, 10, 3, nullptr) == ref20);
            (void) drain_all(m2_mtp);
            CHECK(!m2_mtp.idle_pending());
            CHECK(m2_mtp.generate_spec(p12, 10, 3, nullptr) == ref12);
        }

        // 4b. Asymmetric split (rank 0: blk 0 [0 MoE layers -> bank == nullptr!], rank 1: blk 1..2 [2 MoE layers]).
        //     Exercises short prompts AND >= 512 long prompts (generate_spec + prefill_state) before and after drain
        //     to ensure rank 0 participates in every collective with zero desync/deadlock.
        EngineOptions o2_asym = o1;
        o2_asym.split_layers = true;
        o2_asym.split_at = {1};
        {
            Model m2_asym(exl3_dir.string(), "", 640, 1, o2_asym);
            m2_asym.set_ignore_eos(true);
            CHECK(m2_asym.idle_pending());  // rank 0 has 0 MoE layers, must still reflect rank 1 pending
            CHECK(m2_asym.generate_spec(p12, 10, -1, nullptr) == ref12);
            m2_asym.drain_idle();
            CHECK(m2_asym.idle_pending());
            CHECK(m2_asym.generate_spec(p20, 10, -1, nullptr) == ref20);
            (void) drain_all(m2_asym);
            CHECK(!m2_asym.idle_pending());
            CHECK(m2_asym.generate_spec(p12, 10, -1, nullptr) == ref12);
            // Short and long prompts AFTER full drain on asymmetric split (both generate_spec and prefill_state)
            CHECK(m2_asym.prefill_state(p12, 0));
            CHECK(!m2_asym.idle_pending());
            CHECK(m2_asym.generate_spec(p512, 4, -1, nullptr) == ref512);
            CHECK(m2_asym.prefill_state(p512, 0));
        }
        {
            // Fresh asymmetric split: immediate >= 512 long prompt BEFORE any drain (generate_spec)
            Model m2_asym_long(exl3_dir.string(), "", 640, 1, o2_asym);
            m2_asym_long.set_ignore_eos(true);
            CHECK(m2_asym_long.idle_pending());
            CHECK(m2_asym_long.generate_spec(p512, 4, -1, nullptr) == ref512);
            CHECK(!m2_asym_long.idle_pending());
        }
        {
            // Fresh asymmetric split: immediate >= 512 long prompt BEFORE any drain (prefill_state)
            Model m2_asym_pf(exl3_dir.string(), "", 640, 1, o2_asym);
            m2_asym_pf.set_ignore_eos(true);
            CHECK(m2_asym_pf.idle_pending());
            CHECK(m2_asym_pf.prefill_state(p512, 0));
            CHECK(!m2_asym_pf.idle_pending());
            CHECK(m2_asym_pf.generate_spec(p512, 4, -1, nullptr) == ref512);
        }

        // 4c. Request cancellation during background preload with --split layer (#421 bullet 3):
        //     covers both prefill/post-begin abort (PrefillCancellation + spec_abort) and mid-decode
        //     cancellation (spec_stop + spec_finish) on symmetric (with/without MTP) and asymmetric splits.
        {
            Model m2_cancel(exl3_dir.string(), "", 640, 1, o2_sym);
            m2_cancel.set_ignore_eos(true);
            CHECK(m2_cancel.idle_pending());
            m2_cancel.drain_idle();
            CHECK(m2_cancel.idle_pending());
            {
                PrefillCancellation cancel([] { return true; });
                m2_cancel.spec_begin(p12, 10, -1);
                m2_cancel.spec_abort(0);
            }
            CHECK(m2_cancel.available() && m2_cancel.idle_pending());
            (void) drain_all(m2_cancel);
            CHECK(!m2_cancel.idle_pending());
            CHECK(m2_cancel.generate_spec(p12, 10, -1, nullptr) == ref12);
            CHECK(m2_cancel.generate_spec(p20, 10, -1, nullptr) == ref20);
        }
        {
            EngineOptions o2_mtp = o2_sym;
            o2_mtp.no_mtp = false;
            Model m2_cancel_mtp(exl3_dir.string(), "", 640, 1, o2_mtp);
            m2_cancel_mtp.set_ignore_eos(true);
            CHECK(m2_cancel_mtp.native_mtp() && m2_cancel_mtp.idle_pending());
            m2_cancel_mtp.drain_idle();
            CHECK(m2_cancel_mtp.idle_pending());
            m2_cancel_mtp.spec_begin(p12, 20, 3);
            CHECK(m2_cancel_mtp.spec_advance());
            m2_cancel_mtp.spec_stop();
            CHECK(!m2_cancel_mtp.spec_finish(nullptr).empty());
            CHECK(m2_cancel_mtp.available() && m2_cancel_mtp.idle_pending());
            (void) drain_all(m2_cancel_mtp);
            CHECK(!m2_cancel_mtp.idle_pending());
            CHECK(m2_cancel_mtp.generate_spec(p12, 10, 3, nullptr) == ref12);
        }
        {
            Model m2_asym_cancel(exl3_dir.string(), "", 640, 1, o2_asym);
            m2_asym_cancel.set_ignore_eos(true);
            CHECK(m2_asym_cancel.idle_pending());
            m2_asym_cancel.drain_idle();
            CHECK(m2_asym_cancel.idle_pending());
            {
                PrefillCancellation cancel([] { return true; });
                m2_asym_cancel.spec_begin(p12, 10, -1);
                m2_asym_cancel.spec_abort(0);
            }
            CHECK(m2_asym_cancel.available() && m2_asym_cancel.idle_pending());
            m2_asym_cancel.spec_begin(p12, 20, -1);
            CHECK(m2_asym_cancel.spec_advance());
            m2_asym_cancel.spec_stop();
            CHECK(!m2_asym_cancel.spec_finish(nullptr).empty());
            CHECK(m2_asym_cancel.available() && m2_asym_cancel.idle_pending());
            (void) drain_all(m2_asym_cancel);
            CHECK(!m2_asym_cancel.idle_pending());
            CHECK(m2_asym_cancel.generate_spec(p512, 4, -1, nullptr) == ref512);
        }
        // Post-warm (>= 16 generated tokens) mid-decode cancellation during active decode-step preloading
        // on both symmetric MTP (o2_mtp) and asymmetric non-MTP (o2_asym) --split layer.
        {
            EngineOptions o2_mtp = o2_sym;
            o2_mtp.no_mtp = false;
            Model m2_postwarm_mtp(exl3_dir.string(), "", 640, 1, o2_mtp);
            m2_postwarm_mtp.set_ignore_eos(true);
            CHECK(m2_postwarm_mtp.native_mtp() && m2_postwarm_mtp.idle_pending());
            m2_postwarm_mtp.spec_begin(p4, 64, 3);
            while (m2_postwarm_mtp.spec_tokens().size() < 16u && m2_postwarm_mtp.spec_advance()) {}
            // Last spec_advance() reached generated.size() >= 16 with more == true, executing 1 decode-step preload slice
            // on layer 0 while leaving layer 1 (MTP) pending.
            CHECK(m2_postwarm_mtp.spec_tokens().size() >= 16u && m2_postwarm_mtp.spec_tokens().size() < 64u);
            m2_postwarm_mtp.spec_stop();
            const auto partial = m2_postwarm_mtp.spec_finish(nullptr);
            CHECK(partial.size() >= 16u && partial.size() < 64u);
            CHECK(partial == std::vector<uint32_t>(ref4_64.begin(), ref4_64.begin() + partial.size()));
            CHECK(m2_postwarm_mtp.available() && m2_postwarm_mtp.idle_pending());
            (void) drain_all(m2_postwarm_mtp);
            CHECK(!m2_postwarm_mtp.idle_pending());
            CHECK(m2_postwarm_mtp.generate_spec(p12, 10, 3, nullptr) == ref12);
        }
        {
            Model m2_postwarm_asym(exl3_dir.string(), "", 640, 1, o2_asym);
            m2_postwarm_asym.set_ignore_eos(true);
            CHECK(m2_postwarm_asym.idle_pending());
            m2_postwarm_asym.spec_begin(p4, 64, -1);
            for (int step = 0; step < 15; ++step) {
                CHECK(m2_postwarm_asym.spec_advance());
            }
            // Step 15 reached generated.size() == 16 with more == true, executing 1 decode-step preload slice
            // on rank 1's first MoE layer while leaving its second MoE layer pending.
            CHECK(m2_postwarm_asym.spec_tokens().size() == 16u);
            m2_postwarm_asym.spec_stop();
            const auto partial = m2_postwarm_asym.spec_finish(nullptr);
            CHECK(partial.size() == 16u);
            CHECK(partial == std::vector<uint32_t>(ref4_64.begin(), ref4_64.begin() + partial.size()));
            CHECK(m2_postwarm_asym.available() && m2_postwarm_asym.idle_pending());
            (void) drain_all(m2_postwarm_asym);
            CHECK(!m2_postwarm_asym.idle_pending());
            CHECK(m2_postwarm_asym.generate_spec(p12, 10, -1, nullptr) == ref12);
            CHECK(m2_postwarm_asym.generate_spec(p512, 4, -1, nullptr) == ref512);
        }
        std::fprintf(stderr, "nemochonk-parity [bg-preload #362] 1-GPU & 2-GPU (sym + asym p512 + cancel + MTP + MXFP4 + loans): EXACT\n");
    } else {
        std::fprintf(stderr, "nemochonk-parity [bg-preload #362] 1-GPU (before/during/after/MTP/MXFP4/loans): EXACT\n");
    }
    fs::remove_all(exl3_dir);
}

}  // namespace nemochonk_test
