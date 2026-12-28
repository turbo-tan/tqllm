"""The host half of test_tqsense_readouts_live.py: prompt lengths from a saved load log, and the way out when tqserve dies."""
import os, sys, tempfile, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_tqsense_readouts_live as live

# RTX 5060 Ti, --exact on: the memory fit loaded three times, the last time with a smaller chunk
FITTED = """tqllm: prefill chunk 2048 tokens (4.55 GB free after the KV cache)
tqllm: prefill I8H: batched pass 23.5 ms / 32 cols, native 0.382 ms/col, dequant 78.9 + 0.124 ms/col -> native up to 295 columns
tqllm: prompt park: 8 kept conversations outside the slots (up to 0.95 GB host memory)
tqllm: prefill chunk 2048 tokens (4.67 GB free after the KV cache)
tqllm: prefill I8H: batched pass 23.4 ms / 32 cols, native 0.382 ms/col, dequant 79.4 + 0.122 ms/col -> native up to 296 columns
tqllm: fit: 4.84 GB free (< 5.20 GB margin): prefill buffers 1024
tqllm: prefill chunk 1024 tokens (4.67 GB free after the KV cache)
tqllm: prefill I8H: batched pass 23.3 ms / 32 cols, native 0.380 ms/col, dequant 79.1 + 0.123 ms/col -> native up to 298 columns
"""


class Lengths(unittest.TestCase):
    def test_limit_of_the_load_that_serves(self):
        self.assertEqual(live.measured(FITTED), (298, 298, 1024))
        two = FITTED + "tqllm: prefill Q8_0: batched pass 1.0 ms / 32 cols, dequant 9.0 + 0.1 ms/col -> batched up to 410 columns\n"
        self.assertEqual(live.measured(two), (298, 410, 1024))
        self.assertIsNone(live.measured(FITTED + "tqllm: prefill chunk 512 tokens (4.67 GB free after the KV cache)\n"))
        self.assertIsNone(live.measured(""))

    def test_every_regime_on_its_side_of_the_limit(self):
        for low, high, chunk in ((295, 295, 2048), (348, 348, 2048), (298, 410, 1024), (24, 24, 2048), (700, 700, 2048), (1000, 1000, 1024),
                                 (2048, 2048, 2048), (3000, 4090, 8192)):
            regimes = live.plan(low, high, chunk)
            self.assertEqual(len(regimes), 6)
            for mode, name, n, pos, exact in regimes:
                if not n:
                    self.assertIn("dequant", name)
                    self.assertGreater(high + 16, min(chunk, 4095))
                    continue
                self.assertTrue(pos == sorted(set(pos)) and 0 <= pos[0] and pos[-1] == n - 1, (name, pos))
                self.assertLessEqual(n, min(chunk, 4095))
                if "dequant" in name:  # requests of p + 1 tokens on both sides
                    self.assertTrue(n > high and pos[1] + 1 <= low and sum(p + 1 > high for p in pos) >= 3, (low, high, pos))
                elif "verify" not in name:
                    self.assertTrue(16 < n <= low, name)
        self.assertEqual([r[2] for r in live.plan(1000, 1000, 1024)], [16, 300, 1024, 16, 300, 1024])
        self.assertEqual([r[2] for r in live.plan(2048, 2048, 2048)], [16, 300, 0, 16, 300, 0])

    def test_server_that_dies_while_loading(self):
        nap = live.time.sleep
        with tempfile.TemporaryDirectory() as tmp:  # python itself: ends at once on tqserve's options
            with mock.patch.dict(os.environ, TQLLM_TQSENSE_GGUF="none.gguf"), mock.patch.object(sys, "argv", ["t", sys.executable]), \
                    mock.patch.object(tempfile, "tempdir", tmp), mock.patch.object(live.time, "sleep", lambda s: nap(min(s, 0.05))):
                with self.assertRaisesRegex(SystemExit, "exited while loading"):
                    live.main()
            self.assertEqual(os.listdir(tmp), [])


if __name__ == "__main__":
    unittest.main()
