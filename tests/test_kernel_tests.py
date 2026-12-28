"""tools/kernel_tests.py and tools/dev/kernel_trace.cpp: records, the map and the plan's rules (made-up runs, no GPU)."""
import contextlib
import importlib.util
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "kernel_trace"
spec = importlib.util.spec_from_file_location("kernel_tests", ROOT / "tools" / "kernel_tests.py")
kt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kt)


def ctest(name, command, *labels):
    return {"name": name, "command": command, "properties": [{"name": "LABELS", "value": list(labels)}]}


CTEST = {"tests": [
    ctest("norms", ["/b/test-norms"], "gpu"),
    ctest("attention", ["/b/test-attention", "--fast"], "gpu"),
    ctest("attention_long", ["/b/test-attention", "--long"], "gpu"),
    ctest("server", ["/usr/bin/python3", "tests/server.py"], "gpu"),
    ctest("needs_model", ["/b/test-model"], "gpu"),
    ctest("parser", ["/b/test-parser"], "cpu"),
    {"name": "not_built"},
]}


def trace(argv, kernels, label=None, arch="86", tail="e\n"):
    lines = ["p " + "\t".join(a) for a in argv] + ([f"l {label}"] if label else []) + [f"k {arch} {k}" for k in kernels]
    return kt.read_trace("\n".join(lines) + "\n" + tail)


def runs(arch="86"):
    return [
        trace([["/b/test-norms"], ["ctest"]], ["norm_k", "sum_k"], arch=arch),
        trace([["/b/test-attention", "--fast"], ["ctest"]], ["attn_k"], arch=arch),
        trace([["/b/test-attention", "--long"], ["ctest"]], ["attn_k", "merge_k"], arch=arch),
        trace([["/b/tqserve", "m.gguf"], ["/usr/bin/python3", "tests/server.py"], ["ctest"]], ["norm_k", "moe_k"], arch=arch),
        trace([["/b/tqserve", "big.gguf"], ["bash"]], ["moe_k", "big_k"], label="model:Big", arch=arch),
    ]


def diff(arch="86", **parts):
    return {"archs": {arch: {"same": 9, "changed": [], "added": [], "removed": [], "moved": [], **parts}}, "host": {}}


LIB = "tqllm.dir/src/core/x.cu.o"


class Map(unittest.TestCase):
    def setUp(self):
        self.map = kt.collect(runs(), CTEST)

    def test_a_server_started_by_a_test_counts_for_the_test(self):
        self.assertEqual(self.map["archs"]["86"]["kernels"]["norm_k"], ["norms", "server"])

    def test_one_program_with_two_command_lines_is_two_tests(self):
        k = self.map["archs"]["86"]["kernels"]
        self.assertEqual((k["attn_k"], k["merge_k"]), (["attention", "attention_long"], ["attention_long"]))

    def test_a_gpu_test_without_a_record_is_always_run(self):
        self.assertEqual(kt.merge([self.map])["86"]["always"], {"needs_model"})

    def test_a_process_nobody_knows_is_named(self):
        m = kt.collect([*runs(), trace([["/b/tqserve", "x"]], ["norm_k"])], CTEST)
        self.assertEqual(m["stray"], ["/b/tqserve x"])

    def test_a_graph_node_without_a_name_keeps_its_test_in_every_plan(self):
        m = kt.collect([trace([["/b/test-norms"]], ["norm_k"], tail="? 86\n")], CTEST)
        self.assertIn("norms", kt.merge([m])["86"]["always"])

    def test_a_killed_process_is_no_complete_record(self):
        m = kt.collect([*runs()[1:], trace([["/b/test-norms"]], ["norm_k"], tail="")], CTEST)
        self.assertEqual(kt.merge([m])["86"]["always"], {"norms", "needs_model"})
        killed_early = kt.collect([*runs(), trace([["/b/test-model"]], [], tail="")], CTEST)  # before its first kernel
        self.assertEqual(kt.merge([killed_early])["86"]["always"], {"needs_model"})
        self.assertEqual(killed_early["archs"]["86"]["unknown"], ["needs_model"])

    def test_a_doubt_in_one_map_stays_in_the_joined_map(self):
        doubt = kt.collect([trace([["/b/test-norms"]], ["norm_k"], tail="? 86\ne\n"), *runs()[1:]], CTEST)
        for maps in ([doubt, self.map], [self.map, doubt]):
            self.assertEqual(kt.merge(maps)["86"]["always"], {"norms", "needs_model"})

    def test_a_test_that_only_one_map_knows_stays_in_the_joined_map(self):
        more = {"tests": [*CTEST["tests"], ctest("new_test", ["/b/test-norms", "--new"], "gpu")]}
        newer = kt.collect(runs(), more)
        for maps in ([newer, self.map], [self.map, newer]):
            m = kt.merge(maps)["86"]
            self.assertEqual(m["always"], {"new_test", "needs_model"})
            self.assertEqual(m["programs"]["test-norms"], ["new_test", "norms"])

    def test_a_half_written_last_line_is_no_kernel(self):
        t = kt.read_trace("p /b/test-norms\nk 86 norm_k\nk 86 nor")
        self.assertEqual((t["kernels"], t["ended"]), ({("86", "norm_k")}, False))


class Plan(unittest.TestCase):
    def setUp(self):
        self.maps = [kt.collect(runs(), CTEST)]

    def plan(self, arch="86", **parts):
        return kt.plan(diff(arch, **parts), self.maps)[arch]

    def test_a_changed_kernel_names_its_tests_and_models(self):
        p = self.plan(changed=[[LIB, "moe_k"]])
        self.assertEqual((p["everything"], p["tests"], p["runs"], p["always"]), ([], ["server"], ["model:Big"], ["needs_model"]))

    def test_removed_and_moved_kernels_use_the_old_name(self):
        p = self.plan(removed=[[LIB, "merge_k"]], moved=[[[LIB, "sum_k"], ["tqllm.dir/src/y.cu.o", "total_k"]]])
        self.assertEqual((p["everything"], p["tests"]), ([], ["attention_long", "norms"]))

    def test_a_kernel_without_a_test_means_everything(self):
        self.assertTrue(self.plan(changed=[[LIB, "norm_k"], [LIB, "never_seen_k"]])["everything"])

    def test_a_new_kernel_means_everything(self):
        self.assertTrue(self.plan(added=[[LIB, "new_k"]])["everything"])
        self.assertTrue(self.plan(added=[[LIB, "norm_k"]])["everything"])  # the same name elsewhere proves nothing

    def test_an_architecture_without_a_record_means_everything(self):
        self.assertTrue(self.plan("120", changed=[[LIB, "norm_k"]])["everything"])

    def test_no_change_means_no_test(self):
        p = self.plan()
        self.assertEqual((p["everything"], p["tests"], p["always"]), ([], [], []))

    def test_a_kernel_of_a_test_program_is_that_test(self):
        p = self.plan(added=[["test-norms.dir/tests/norms.cu.o", "new_k"]])
        self.assertEqual((p["everything"], p["tests"]), ([], ["norms"]))

    def test_a_benchmark_or_plugin_means_everything(self):  # no ctest starts it by its name: a test may load it
        for target in ("slots-bench", "tq-example-plugin-new"):
            self.assertTrue(self.plan(added=[[f"{target}.dir/tests/x.cu.o", "new_k"]])["everything"], target)

    def test_a_model_run_without_a_complete_record_is_no_ctest(self):
        big = trace([["/b/tqserve", "big.gguf"]], ["big_k"], label="model:Big", tail="? 86\ne\n")
        self.maps = [kt.collect([*runs()[:4], big], CTEST)]
        p = self.plan(changed=[[LIB, "norm_k"]])
        self.assertEqual((p["runs"], p["always"]), (["model:Big"], ["needs_model"]))

    def test_library_objects_of_other_targets_are_not_a_test_program(self):
        self.assertTrue(self.plan(changed=[["tqllm-flashnext.dir/src/z.cu.o", "never_seen_k"]])["everything"])

    def test_a_second_record_fills_the_gaps_of_the_first(self):
        self.maps.append(kt.collect([trace([["/b/test-model"]], ["norm_k"])], CTEST))
        self.assertEqual(self.plan(changed=[[LIB, "norm_k"]])["always"], [])

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            (d / "1.trace").write_text("p /b/test-norms\nk 86 norm_k\ne\n")
            (d / "ctest.json").write_text(json.dumps(CTEST))
            (d / "diff.json").write_text(json.dumps(diff(changed=[[LIB, "norm_k"]])))
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(kt.main(["collect", "--traces", t, "--build", str(d / "ctest.json"), "-o", str(d / "m.json")]), 0)
                self.assertEqual(kt.main(["plan", str(d / "diff.json"), str(d / "m.json")]), 0)
                self.assertEqual(kt.main(["plan", str(d / "diff.json")]), 0)
                self.assertEqual(kt.main(["plan", str(d / "none.json")]), 2)
            self.assertIn("-R '^(attention|attention_long|needs_model|norms|server)$'", out.getvalue())
            self.assertIn("RUN EVERYTHING", out.getvalue())


@unittest.skipUnless(sys.platform == "linux" and shutil.which("c++"), "needs Linux and a C++ compiler")
class Trace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.dir = pathlib.Path(folder.name)
        flags = ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{DATA}"]
        fake = str(DATA / "fake_run.cpp")
        for args in ([str(ROOT / "tools/dev/kernel_trace.cpp"), "-fPIC", "-shared", "-o", "trace.so", "-ldl"],
                     [fake, "-fPIC", "-shared", "-DFAKE_CUPTI", "-o", "cupti.so"],
                     [fake, "-fPIC", "-shared", "-DFAKE_CUDA", "-Wl,-soname,libcuda.so.1", "-o", "cuda.so"],
                     [fake, "-o", "run", "-ldl"]):
            subprocess.run([*flags, *args], check=True, cwd=cls.dir)

    def run_program(self, what, folder=True):
        """(command, the records it wrote); the settings of a run that is being recorded for real never reach it"""
        out = pathlib.Path(tempfile.mkdtemp(dir=self.dir))
        env = {k: v for k, v in os.environ.items() if not k.startswith(("TQLLM_KERNEL_TRACE", "CUDA_INJECTION64"))}
        env |= {"TQLLM_KERNEL_TRACE_LABEL": "model:Small", "TQLLM_KERNEL_TRACE_CUPTI": str(self.dir / "cupti.so")}
        if folder:
            env["TQLLM_KERNEL_TRACE_DIR"] = str(out)
        command = [str(self.dir / x) for x in ("run", "trace.so", "cupti.so", "cuda.so")] + [what]
        subprocess.run(command, env=env, check=True, cwd=out)
        return command, [kt.read_trace(f.read_text()) for f in out.iterdir()]

    def test_records_each_kernel_once_with_command_and_label(self):
        command, (r,) = self.run_program("launches")
        self.assertEqual(r["argv"][0], command)
        self.assertEqual((r["label"], r["ended"]), ("model:Small", True))
        self.assertEqual((r["kernels"], r["unknown"]), ({("86", "_Z5sum_kv"), ("86", "_Z7scale_kv")}, set()))

    def test_without_a_folder_nothing_is_written_also_inside_a_recorded_run(self):
        live = self.dir / "live"
        live.mkdir()
        with unittest.mock.patch.dict(os.environ, {"TQLLM_KERNEL_TRACE_DIR": str(live)}):
            self.assertEqual(self.run_program("launches", folder=False)[1], [])
        self.assertEqual(list(live.iterdir()), [])

    def test_a_graph_call_that_adds_or_replaces_a_kernel_leaves_a_doubt(self):
        ids = dict(re.findall(r"CBID_(cuGraph\w+) = (\d+)", (DATA / "cupti_driver_cbid.h").read_text()))
        self.assertEqual(len(ids), 10)
        for name, number in ids.items():
            _, (r,) = self.run_program(number)
            self.assertEqual((r["kernels"], r["unknown"]), (set(), {"86"}), name)

    def test_the_card_is_asked_each_time_and_a_failure_is_a_doubt(self):
        _, (r,) = self.run_program("contexts")
        self.assertEqual((r["kernels"], r["unknown"]), ({("86", "_Z5sum_kv"), ("120", "_Z5sum_kv")}, {"0"}))


if __name__ == "__main__":
    unittest.main()
