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
        self.assertIn("cudaEventRecord(sp.row_ev[slot].get(), s())", helper)
        self.assertIn("row_ev_used[slot] = true;", helper)
        self.assertIn("cudaEventRecord(rows_done.get(), s())", helper)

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


if __name__ == "__main__":
    unittest.main()
