"""tools/kernel_diff.py on small real cubins (tests/data/kernel_diff/sample.cu, compiled in variants): no GPU, no toolkit."""
import contextlib
import importlib.util
import io
import json
import pathlib
import shutil
import struct
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "kernel_diff"
spec = importlib.util.spec_from_file_location("kernel_diff", ROOT / "tools" / "kernel_diff.py")
kd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kd)


class KernelDiff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)

    def build(self, name, archs=("86", "120"), objects=("a.cu.o",), patch=None):
        """a build folder whose objects are stored cubins of one variant"""
        d = self.dir / f"{name}-{len(list(self.dir.iterdir()))}"
        d.mkdir()
        for o in objects:
            for arch in archs:
                shutil.copy(DATA / f"{name}.sm_{arch}.bin", d / f"{o}.sm_{arch}.cubin")
                if patch:
                    p = d / f"{o}.sm_{arch}.cubin"
                    p.write_bytes(patch(p.read_bytes()))
        return d

    def diff(self, a, b, archs=None):
        return kd.compare(kd.snapshot(a), kd.snapshot(b), archs)["archs"]

    def counts(self, r):
        return {c: len(r[c]) for c in ("changed", "added", "removed", "moved")}

    NOTHING = {"changed": 0, "added": 0, "removed": 0, "moved": 0}

    def test_all_kernels_are_found_on_each_architecture(self):
        s = kd.snapshot(self.build("base"))
        self.assertEqual({a: len(k) for a, k in s["objects"]["a.cu.o"].items()}, {"86": 3, "120": 3})

    def test_a_second_build_changes_nothing(self):
        for variant in ("rebuilt", "comment"):
            for arch, r in self.diff(self.build("base"), self.build(variant)).items():
                self.assertEqual((r["same"], self.counts(r)), (3, self.NOTHING), (variant, arch))

    def test_only_the_edited_kernel_changes(self):
        for arch, r in self.diff(self.build("base"), self.build("order")).items():
            self.assertEqual((r["same"], self.counts(r)), (2, {**self.NOTHING, "changed": 1}), arch)
            self.assertIn("sum_k", r["changed"][0][1])

    def test_a_constant_table_counts_for_every_kernel_of_its_file(self):
        r = self.diff(self.build("base", ["86"]), self.build("table", ["86"]))["86"]
        self.assertEqual((r["same"], len(r["changed"])), (0, 3))

    def test_a_new_name_with_the_same_code_is_moved(self):
        r = self.diff(self.build("base", ["86"]), self.build("renamed", ["86"]))["86"]
        self.assertEqual((r["same"], self.counts(r)), (2, {**self.NOTHING, "moved": 1}))
        self.assertIn("sum_k", r["moved"][0][0][1])
        self.assertIn("total_k", r["moved"][0][1][1])

    def test_a_kernel_in_another_file_is_moved(self):
        r = self.diff(self.build("base", ["86"]), self.build("base", ["86"], objects=["b.cu.o"]))["86"]
        self.assertEqual((r["same"], self.counts(r)), (0, {**self.NOTHING, "moved": 3}))

    def test_added_and_removed_leave_the_other_kernels_alone(self):
        # a kernel more moves the section numbers and ptxas's numbers of the division routines of all others
        a, b = self.build("base"), self.build("added")
        for arch, r in self.diff(a, b).items():
            self.assertEqual((r["same"], self.counts(r)), (3, {**self.NOTHING, "added": 1}), arch)
        for arch, r in self.diff(b, a).items():
            self.assertEqual((r["same"], self.counts(r)), (3, {**self.NOTHING, "removed": 1}), arch)

    def test_one_flipped_byte_of_code_or_kernel_information_counts(self):
        for section in (".text.", ".nv.info."):
            def flip(data):
                e = kd.Elf(data)
                s = next(s for s in e.sec if s["name"].startswith(section) and "sum_k" in s["name"])
                out = bytearray(data)
                out[s["off"] + s["size"] - 1] ^= 1
                return bytes(out)
            r = self.diff(self.build("base", ["86"]), self.build("base", ["86"], patch=flip))["86"]
            self.assertEqual(self.counts(r), {**self.NOTHING, "changed": 1}, section)

    def test_an_unknown_section_counts_for_every_kernel(self):
        def rename(data):  # the callgraph section under a name the tool has never seen
            return data.replace(b"\0.nv.callgraph\0", b"\0.nv.callgrapz\0")
        r = self.diff(self.build("base", ["86"]), self.build("base", ["86"], patch=rename))["86"]
        self.assertEqual(len(r["changed"]), 3)

    def test_an_architecture_in_one_build_only_is_an_error(self):
        a, b = self.build("base", ("86", "120")), self.build("base", ["86"])
        with self.assertRaises(kd.Bad):
            self.diff(a, b)
        self.assertEqual(self.diff(a, b, ["86"])["86"]["same"], 3)

    def test_a_damaged_or_empty_input_is_an_error(self):
        with self.assertRaises((kd.Bad, struct.error)):
            kd.snapshot(self.build("base", ["86"], patch=lambda d: d[:200]))
        empty = self.dir / "empty"
        empty.mkdir()
        with self.assertRaises(kd.Bad):
            kd.snapshot(empty)

    def test_compile_hashes_go_and_the_rest_of_the_name_stays(self):
        a = "_ZN5tqllm2x356_GLOBAL__N__0123abcd_15_x3_pmoe_wide_cu_89abcdef_363896817xw_pmoe_wide_gemvEv"
        b = "_ZN5tqllm2x356_GLOBAL__N__fedcba98_15_x3_pmoe_wide_cu_01234567_411663017xw_pmoe_wide_gemvEv"
        self.assertEqual(kd.norm(a), kd.norm(b))
        self.assertIn("x3_pmoe_wide_cu", kd.norm(a))
        c = "_ZN38_GLOBAL__N__7687e039_9_sample_cu_table5sum_kEPKfPf"  # the first global symbol of the file in place of a hash
        self.assertEqual(kd.norm(c), kd.norm(c.replace("7687e039", "aeded44d")))
        self.assertTrue(kd.norm(c).endswith("5sum_kEPKfPf"))
        self.assertNotEqual(kd.norm(a), kd.norm(a.replace("gemvEv", "gemwEv")))
        for plain in ("_ZN10tqllm_cuda18bf16_rows_to_f32_kEPK13__nv_bfloat16Pfl", "_Z7gemv_12345678kv"):
            self.assertEqual(kd.norm(plain), plain)

    def test_command_line(self):
        a, b, c = self.build("base"), self.build("rebuilt"), self.build("order")
        snap, result = str(self.dir / "a.json"), self.dir / "r.json"
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(kd.main(["snapshot", str(a), "-o", snap]), 0)
            self.assertEqual(kd.main(["diff", snap, str(b)]), 0)
            self.assertEqual(kd.main(["diff", snap, str(c), "--json", str(result)]), 1)
            self.assertEqual(kd.main(["diff", snap, str(self.dir / "none")]), 2)
        self.assertIn("sm_86: same 2, changed 1, added 0, removed 0", out.getvalue())
        self.assertEqual(sorted(json.loads(result.read_text())["archs"]), ["120", "86"])


if __name__ == "__main__":
    unittest.main()
