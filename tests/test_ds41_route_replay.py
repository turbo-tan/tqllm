from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "perf"))
import ds41_route_replay as replay

WRITER = sys.argv.pop()


class RouteReplayTest(unittest.TestCase):
    def test_writer_and_policy_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "route.bin"
            subprocess.run([WRITER, path], check=True)
            header, records = replay.read_trace(path)
            self.assertEqual((header.lo, header.hi, header.experts, header.top_k), (1, 2, 8, 2))
            self.assertEqual(records[0].slots, (3, 0, 1))
            self.assertEqual(records[1].ids, (2, 0))
            self.assertEqual(records[1].missed, (2,))
            result = replay.analyze(header, records)[1]
            self.assertEqual(result.totals["observed"].misses, 4)
            self.assertEqual(result.totals["observed"].bytes, 64)
            self.assertEqual(result.totals["current"].misses, 4)
            self.assertEqual(result.current_mismatches, 0)
            self.assertEqual(result.reuse["cold"], 5)
            self.assertEqual(result.totals["observed"].previous, 0)
            self.assertEqual(set(result.totals), {"observed", "current", "lru", "decayed", "protected"})
            proc = subprocess.run([sys.executable, replay.__file__, path], check=True, capture_output=True, text=True)
            self.assertIn("| all | - | 6 | protected |", proc.stdout)
            original = path.read_bytes()
            failed = subprocess.run([WRITER, path], capture_output=True, text=True)
            self.assertEqual(failed.returncode, 3)
            self.assertEqual(failed.stderr.count("warning:"), 1)
            self.assertEqual(path.read_bytes(), original)
            path.write_bytes(original[:-1])
            with self.assertRaisesRegex(ValueError, "truncated"):
                replay.read_trace(path)

    def test_prefill_is_optional_and_reported_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "route.bin"
            subprocess.run([WRITER, f"all:{path}"], check=True)
            header, records = replay.read_trace(path)
            self.assertTrue(records[0].prefill)
            self.assertEqual(records[0].ids, (5, 1, 4, 2))
            result = replay.analyze(header, records)[1]
            self.assertEqual((result.prefill.misses, result.prefill.bytes), (3, 48))
            self.assertEqual(result.steps, 6)

    def test_protected_reserve_and_warm_start(self):
        # Six distinct requests; one frequently reused resident and two scratch slots.
        seed = replay.Seed(0, 1, 3, 10, True, 4, (0, 1, 2), (1, 2, 3),
                           ((20.0, 0, 20), (1.0, 1, 1), (1.0, 1, 1)) + ((0., 0, 0),) * 4)
        header = replay.Header(1, 7, 2, 0, 1, 64, 32, 1, "test")
        records = [seed, replay.Route(False, 0, 1, 1, 3, 2, 2, 20, (3, 4), (3, 4)),
                   replay.Route(False, 0, 2, 1, 3, 2, 2, 20, (5, 6), (5, 6)),
                   replay.Route(False, 0, 3, 1, 3, 2, 1, 10, (0, 5), (0,))]
        result = replay.analyze(header, records)[0]
        self.assertEqual(result.totals["lru"].misses, 5)
        self.assertEqual(result.totals["protected"].misses, 4)
        self.assertEqual(result.totals["protected"].bytes, 40)
        self.assertEqual(result.totals["protected"].requested, 6)
        self.assertEqual(result.totals["observed"].previous, 0)

    def test_verify_multi_token_and_opt_bound(self):
        seed = replay.Seed(0, 10, 3, 100, True, 4, (1, 2, 0), (1, 2, 3),
                           ((1.0, 0, 1),) * 8)
        header = replay.Header(1, 8, 2, 0, 1, 64, 32, 1, "test")
        # Multi-token verify records: r1 needs {0,3} (evicts 2 under OPT vs 1 under LRU),
        # r2 needs {0,1} (OPT hits, LRU misses), r3 needs {3,1} (both hit).
        r1 = replay.Route(False, 0, 10, 2, 3, 2, 1, 100, (0, 3, 3, 0), (3,))
        r2 = replay.Route(False, 0, 12, 2, 3, 2, 1, 100, (0, 1, 1, 0), (1,))
        r3 = replay.Route(False, 0, 14, 1, 3, 2, 0, 0, (3, 1), ())
        opt_m = replay.simulate_decode_capacity([r1, r2, r3], 3, seed.slots, "opt")
        lru_m = replay.simulate_decode_capacity([r1, r2, r3], 3, seed.slots, "lru")
        self.assertEqual(opt_m, 1)
        self.assertEqual(lru_m, 2)
        self.assertLess(opt_m, lru_m)


if __name__ == "__main__":
    unittest.main()
