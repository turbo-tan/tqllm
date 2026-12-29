"""Check ordering invariants that would otherwise require timing a DMA race."""

from pathlib import Path
import re
import unittest


DS41 = Path(__file__).resolve().parents[1] / "src/models/deepseek/ds41"


class SuperPrefillTest(unittest.TestCase):
    def test_each_synchronous_gather_fences_pinned_slot_zero(self):
        src = (DS41 / "ds41_cuda_super_prefill.cpp").read_text()
        uploads = re.findall(
            r"cudaMemcpyAsync\((?:pf\.y|pf\.q|engram_input), (?:emb_buf|eng_buf),[^;]+;\s*([^\n]+)",
            src,
        )
        self.assertEqual(len(uploads), 3)
        self.assertEqual(uploads, ["record_row_upload(0);"] * 3)
        helper = src.split("auto record_row_upload =", 1)[1].split("};", 1)[0]
        self.assertIn("row_slot(slot).copied.record(s(),", helper)
        # slot 0 is the engine's own block: every gather into it goes through take(), which waits for that fence
        self.assertIn("return slot == 0 ? row_stage : sp.row_alt;", src)
        self.assertEqual(len(re.findall(r"float \*(?:emb_buf|eng_buf) = row_stage\.take\(", src)), 3)
        self.assertEqual(src.count("row_slot(slot).copied.wait("), 2)  # both read-ahead workers

    def test_workers_join_before_jobs_die_and_catch_uses_live_workspace(self):
        src = (DS41 / "ds41_cuda_super_prefill.cpp").read_text()
        body = src.split("uint32_t Ds41Cuda::prefill_layer_major_super", 1)[1]
        for worker, job in (("h2d_worker", "run_h2d_job"), ("d2h_worker", "run_d2h_job")):
            with self.subTest(worker=worker):
                self.assertRegex(body, rf"(?s)auto {job} = .*std::optional<SuperPipeWorker> {worker}")
                self.assertIn(f"if (!{worker}) {worker}.emplace(dev_id);", body)
        self.assertIn("if (!row_worker) row_worker.emplace(dev_id);", body)
        cleanup = body.split("} catch (const PrefillCancelled &)", 1)[1]
        self.assertNotRegex(cleanup, r"\bsp\.(?:h2d|d2h)_stream")
        self.assertEqual(cleanup.count("drain_super_streams();"), 2)
        drain = body.split("auto drain_super_streams =", 1)[1].split("};", 1)[0]
        self.assertIn("if (const auto *live = super_pf_work.get())", drain)

    def test_shared_expert_fallback_stages_float_input(self):
        src = (DS41 / "ds41_cuda_prefill.cpp").read_text()
        fallback = src.split("const int fb_step = std::min(e.chunk, pf.win_cap);", 1)[1]
        before_project = fallback.split("run_prefill_shared_expert_sublayer(", 1)[0]
        self.assertRegex(
            before_project,
            r"if \(!w\.shared_gate\.mat\.fmt \|\| !w\.shared_up\.mat\.fmt \|\|\s*"
            r"w\.shared_gate\.mat\.fmt->has_a8\(\) \|\| w\.shared_up\.mat\.fmt->has_a8\(\)\)",
        )
        self.assertIn("common::half_to_f32(pf.xh, pf.y, nd * H, e.s())", before_project)

    def test_radix_retry_waits_for_all_threads_to_read_shared_threshold(self):
        src = (DS41 / "ds41_attn.cu").read_text()
        retry = src.split("uint32_t thresh = 0u;", 2)[-1].split("const bool fallback_blk8", 1)[0]
        self.assertRegex(retry, r"(?s)thresh <= float_to_sortable_u32\(-INFINITY\).*"
                                 r"__syncthreads\(\);\s*radix_topk_threshold\(")

    def test_workspace_diagnostics_follow_the_profiler(self):
        src = (DS41 / "ds41_cuda_super_prefill.cpp").read_text()
        allocation = src.split("if (alloc_ok) {")[-1].split("super_pf_work = std::move(sp);", 1)[0]
        self.assertRegex(allocation, r"\s*if \(prof\.on\) \{")
        self.assertNotIn('getenv("TQLLM_DEBUG")', allocation)

    def test_ds41_host_decisions_are_deterministic(self):
        moe_src = (DS41 / "ds41_cuda_prefill_moe.cpp").read_text()
        self.assertNotIn("host_tier_read_into_done", moe_src)
        self.assertIn("ds41_plan_pipe_waves(", moe_src)
        self.assertIn("det_tick()", moe_src)

        sp_src = (DS41 / "ds41_cuda_super_prefill.cpp").read_text()
        self.assertNotIn("wi0_routed.done(", sp_src)
        self.assertNotIn("SpanEma", sp_src)
        self.assertNotIn("cudaEventElapsedTime", sp_src)
        self.assertIn("ds41_super_admit_rem_gpu_ms(", sp_src)
        self.assertIn("ds41_super_admit_trigger_wi(", sp_src)

        pf_src = (DS41 / "ds41_cuda_prefill.cpp").read_text()
        for fname in ("ds41_cuda_prefill.cpp", "ds41_cuda_prefill_moe.cpp", "ds41_cuda_super_prefill.cpp",
                      "ds41_cuda_forward.cpp", "ds41_cuda.cpp"):
            self.assertNotIn("drip_bw_bpus =", (DS41 / fname).read_text(), msg=fname)
        self.assertNotIn("cudaEventQuery(drip_t1", pf_src)
        full_bank_body = pf_src.split("bool used_gpu_resident = false;", 1)[1].split("if (used_gpu_resident)", 1)[0]
        self.assertIn("bank->det_tick();", full_bank_body)

        load_src = (DS41 / "ds41_cuda_load.cpp").read_text()
        self.assertRegex(load_src, r"bank->set_deterministic\(true,\s*(?:/\*[^*]*\*/\s*)?1u?\);")

        fwd_src = (DS41 / "ds41_cuda_forward.cpp").read_text()
        self.assertEqual(fwd_src.count("bank->det_tick();"), 3)

        cuda_src = (DS41 / "ds41_cuda.cpp").read_text()
        verify_body = cuda_src.split("void Ds41Cuda::run_verify_moe_routed(", 1)[1].split("if (run_moe_cpu_lane(", 1)[0]
        self.assertIn("if (bank) bank->det_tick();", verify_body)
        self.assertEqual(cuda_src.count("det_tick();"), 1)
        self.assertEqual(moe_src.count("det_tick();"), 1)

        experts = DS41.parents[2] / "experts"
        self.assertNotIn("host_tier_read_into_done", (experts / "tq3_expert_cache.hpp").read_text())
        self.assertNotIn("host_tier_read_into_done", (experts / "mixed_expert_cache_ops.cpp").read_text())


if __name__ == "__main__":
    unittest.main()
