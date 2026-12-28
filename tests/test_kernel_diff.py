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

    def patched(self, change, archs=("86",)):
        """the comparison of the base build with a copy in which change(elf, bytearray) edited each cubin"""
        def patch(data):
            out = bytearray(data)
            change(kd.Elf(data), out)
            self.assertNotEqual(bytes(out), data)
            return bytes(out)
        return self.diff(self.build("base", archs), self.build("base", archs, patch=patch))

    @staticmethod
    def header(e, out, name, field, value):
        """sets a field (byte offset in the 64-byte section header) of the section whose name contains `name`"""
        i = next(i for i, s in enumerate(e.sec) if name in s["name"])
        shoff, = struct.unpack_from("<Q", out, 40)
        struct.pack_into("<Q", out, shoff + 64 * i + field, value)

    def test_alignment_of_shared_memory(self):  # it moves the start of dynamic shared memory; the code stays the same
        for arch, r in self.diff(self.build("base"), self.build("align")).items():
            self.assertEqual((r["same"], self.counts(r)), (2, {**self.NOTHING, "changed": 1}), arch)
            self.assertIn("sum_k", r["changed"][0][1])
        for arch, r in self.patched(lambda e, out: self.header(e, out, ".nv.shared._ZN", 48, 64), ("86", "120")).items():
            self.assertEqual(len(r["changed"]), 1, arch)

    def test_size_and_kind_of_a_variable(self):  # a[1] to a[4] inside the padding; __device__ to __managed__
        for variant in ("size", "managed"):
            for arch, r in self.diff(self.build("base"), self.build(variant)).items():
                self.assertEqual((r["same"], len(r["changed"])), (0, 3), (variant, arch))

    def test_section_flags(self):  # older toolkits keep the number of barriers there
        def flags(e, out):
            i = next(s for s in e.sec if s["name"].startswith(".text.") and "sum_k" in s["name"])
            self.header(e, out, i["name"], 8, i["flags"] | 0x100000)
        self.assertEqual(self.counts(self.patched(flags)["86"]), {**self.NOTHING, "changed": 1})

    def test_parameter_block_of_another_kernel(self):
        def swap(e, out):
            syms = e.symbols(next(i for i, s in enumerate(e.sec) if s["name"] == ".symtab"))
            other = next(i for i, x in enumerate(syms) if x[0].startswith(".nv.constant0.") and "scale_k" in x[0])
            s = next(s for s in e.sec if s["name"].startswith(".nv.info.") and "sum_k" in s["name"])
            at = s["off"]
            for fmt, attr, val in kd.nv_info(e.data(s)):
                if attr == kd.PARAM_CBANK:
                    struct.pack_into("<I", out, at + 4, other)
                at += 4 + (len(val) if fmt == 4 else 0)
        self.assertEqual(self.counts(self.patched(swap)["86"]), {**self.NOTHING, "changed": 1})

    def test_two_new_kernels_with_the_code_of_one_old_one(self):
        r = self.diff(self.build("base", ["86"]), self.build("twins", ["86"]))["86"]
        self.assertEqual((r["same"], self.counts(r)), (2, {**self.NOTHING, "moved": 1, "added": 1}))
        r = self.diff(self.build("twins", ["86"]), self.build("base", ["86"]))["86"]
        self.assertEqual((r["same"], self.counts(r)), (2, {**self.NOTHING, "moved": 1, "removed": 1}))

    def test_device_data_without_a_kernel(self):
        def no_kernels(value):
            def patch(data):  # the parameter blocks under another name: no function counts as a kernel any more
                out = bytearray(data.replace(b"\0.nv.constant0.", b"\0.nv.constanX0."))
                e = kd.Elf(data)
                at = next(s for s in e.sec if s["name"] == ".nv.constant3")["off"]
                out[at] = value
                return bytes(out)
            return patch
        a, b, c = (self.build("base", ["86"], patch=no_kernels(v)) for v in (1, 1, 2))
        self.assertEqual(self.counts(self.diff(a, b)["86"]), self.NOTHING)
        self.assertEqual(self.counts(self.diff(a, c)["86"]), {**self.NOTHING, "changed": 1})

    def test_sm_120_and_sm_120a_are_different_code(self):
        def build(suffixes):
            d = self.dir / f"v{len(list(self.dir.iterdir()))}"
            d.mkdir()
            for suffix, variant in suffixes:
                shutil.copy(DATA / f"{variant}.sm_120.bin", d / f"a.cu.o.sm_120{suffix}.cubin")
            return d
        self.assertEqual(len(self.diff(build([("", "base")]), build([("a", "base")]))["120"]["changed"]), 3)
        both = build([("", "base"), ("a", "base")])
        self.assertEqual(self.counts(self.diff(both, build([("", "base"), ("a", "base")]))["120"]), self.NOTHING)
        for edited in ([("", "order"), ("a", "base")], [("", "base"), ("a", "order")]):
            self.assertEqual(len(self.diff(both, build(edited))["120"]["changed"]), 1)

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
        with self.assertRaises(kd.Bad):  # asked for, but in neither build
            self.diff(b, self.build("base", ["86"]), ["86", "120"])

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

    def test_digits_in_the_names_around_the_unnamed_namespace(self):
        for outer in ("2x3", "5q4_km", "5u4h_a", "10fp8_gemm_k", "4b256", "12a_1234_b5678"):
            for tail in (b"89abcdef", b"89abcdef_36389681", b"table", b"k12"):
                def name(h, t=tail):
                    inner = f"_GLOBAL__N__{h}_15_x3_pmoe_wide_cu_{t.decode()}"
                    return f"_ZN5tqllm{outer}{len(inner)}{inner}17xw_pmoe_wide_gemvINS_9Mul1CodecILi10EEEEEvPKfi"
                same = {kd.norm(name("0123abcd")), kd.norm(name("fedcba98"))}
                self.assertEqual(same, {f"_ZN5tqllm{outer}N_GLOBAL__N_#_15_x3_pmoe_wide_cu_#17xw_pmoe_wide_gemvINS_9Mul1CodecILi10EEEEEvPKfi"})

    def test_two_kernels_with_one_name_are_an_error(self):
        def twice(data):
            return data.replace(b"5sum_k", b"5sum_#").replace(b"7scale_kILi1E", b"7scale_kILi2E")
        with self.assertRaises(kd.Bad):
            kd.snapshot(self.build("base", ["86"], patch=twice))

    def test_an_object_of_a_deleted_source_does_not_count(self):
        ninja = "rule cc\n  command = true\nbuild CMakeFiles/lib.dir/a$ b.cu.o: cc ../a$ b.cu | x.h\nbuild lib.a $\n  other.o: cc y\n"
        make = "CMakeFiles/lib.dir/a\\ b.cu.o: flags.make\n\techo\nCMakeFiles/lib.dir/a\\ b.cu.o: ../a.cu\n"
        for graph, text in (("build.ninja", ninja), ("CMakeFiles/lib.dir/build.make", make)):
            d = self.dir / graph.replace("/", "_")
            (d / "CMakeFiles/lib.dir").mkdir(parents=True)
            for f in ("CMakeCache.txt", "Makefile", "CMakeFiles/lib.dir/a b.cu.o", "CMakeFiles/lib.dir/old.cu.o"):
                (d / f).write_text("")
            (d / graph).write_text(text)
            self.assertEqual({o for o in kd.active_objects(d) if "lib.dir" in o}, {"CMakeFiles/lib.dir/a b.cu.o"})
        with self.assertRaises(kd.Bad):
            (d / "Makefile").unlink()
            kd.active_objects(d)

    def test_an_unfinished_build_is_an_error(self):
        a, b = kd.snapshot(self.build("base")), kd.snapshot(self.build("base"))
        b["missing"] = ["CMakeFiles/lib.dir/b.cu.o"]
        with self.assertRaises(kd.Bad):
            kd.compare(a, b)
        a["missing"] = b["missing"]
        self.assertEqual(kd.compare(a, b)["missing"], b["missing"])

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
        self.assertIn("Not compared: PTX", out.getvalue())
        self.assertEqual(sorted(json.loads(result.read_text())["archs"]), ["120", "86"])


if __name__ == "__main__":
    unittest.main()
