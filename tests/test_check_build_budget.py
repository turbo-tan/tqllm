"""tools/check_build_budget.py: each rule it claims (synthetic inputs, no build)."""
import importlib.util
import pathlib
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "check_build_budget", pathlib.Path(__file__).resolve().parents[1] / "tools" / "check_build_budget.py")
cb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cb)


class BuildBudget(unittest.TestCase):
    def test_budget_file_has_every_limit(self):
        b = cb.read_budget()
        for key in ("object_sass_instr", "object_seconds_ninja", "arch_tolerance", "cu_launch_sites"):
            self.assertIn(key, b)
        self.assertAlmostEqual(b["arch_tolerance"], 0.05)

    def test_ninja_log_latest_entry_wins(self):
        log = "# ninja log v5\n0\t1000\t0\ta.o\tx\n0\t90000\t0\tb.cu.o\ty\n5\t2005\t0\ta.o\tz\n"
        self.assertEqual(cb.parse_ninja_log(log), {"a.o": 2.0, "b.cu.o": 90.0})

    def test_arch_within_tolerance_passes(self):
        self.assertEqual(cb.arch_verdict({"86": 100.0, "70": 104.9, "120": 101.0}, 0.05), [])

    def test_arch_over_tolerance_fails(self):
        bad = cb.arch_verdict({"86": 100.0, "70": 106.0}, 0.05)
        self.assertEqual(len(bad), 1)
        self.assertIn("sm_70", bad[0])

    def test_object_over_ninja_limit_fails(self):
        with tempfile.TemporaryDirectory() as d:
            pathlib.Path(d, ".ninja_log").write_text("# ninja log v5\n0\t150000\t0\tbig.cu.o\th\n0\t1000\t0\tsmall.cpp.o\th\n")
            bad, report = cb.build_dir_check(d, {"object_seconds_ninja": 100.0}, top=10)
            self.assertEqual(len(bad), 1)
            self.assertIn("big.cu.o", bad[0])
            self.assertTrue(any("big.cu.o" in r for r in report))

    def test_launch_sites_count_own_inc_files(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d)
            (p / "k.inc").write_text("k1<<<1, 1>>>(); k2<<<1, 1>>>();\n")
            (p / "a.cu").write_text('#include "k.inc"\nvoid f() { k3<<<1, 1>>>(); }\n')
            self.assertEqual(cb.launch_sites(cb.unit_text(p / "a.cu")), 3)

    def test_repository_within_static_budget(self):
        bad, _ = cb.static_check(cb.read_budget())
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
