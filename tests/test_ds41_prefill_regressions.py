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


if __name__ == "__main__":
    unittest.main()
