"""tools/gate.sh accounts for every skip: run on a small ctest tree with scripts as tests (no build, no GPU)."""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GATE = REPO / "tools" / "gate.sh"
ENV_EXAMPLE = "TQLLM_TEST_MODEL=/path\nTQLLM_NEW_MODEL=/path\n# optional: TQLLM_EXTRA=/path\n# setting: TQLLM_KNOB\n"


def reads(*names):  # C++ source of a test that reads these variables
    return "".join(f'getenv("{n}"); ' for n in names)


class GateSkips(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.src, self.build = self.d / "src", self.d / "build"
        for p in (self.src / "tests", self.src / "tools", self.build, self.d / "bin"):
            p.mkdir(parents=True)
        self.cmake, self.ctest = "", ""
        self.gpu("RTX 3090, 8.6")

    def script(self, path, text):
        path.write_text("#!/bin/sh\n" + text)
        path.chmod(0o755)

    def gpu(self, *cards):
        rows = [c.split(", ") for c in cards]
        names, caps = ("\\n".join(r[i] for r in rows) for i in (0, 1))
        self.script(self.d / "bin" / "nvidia-smi", f"case \"$*\" in *compute_cap*) printf '{caps}\\n';; *) printf '{names}\\n';; esac\n")

    def add(self, name, body, source="", props="SKIP_RETURN_CODE 77"):
        self.script(self.build / f"test-{name}", body)
        (self.src / "tests" / f"{name}.cpp").write_text(source)
        self.cmake += f"add_executable(test-{name} tests/{name}.cpp)\n"
        self.ctest += f'add_test({name} "{self.build}/test-{name}")\nset_tests_properties({name} PROPERTIES {props})\n'

    def gate(self, skips="", src=None, **env):
        (self.src / "CMakeLists.txt").write_text(self.cmake)
        (self.src / "tools" / "gate.env.example").write_text(ENV_EXAMPLE)
        (self.src / "tools" / "gate_skips.txt").write_text(skips)
        (self.build / "CTestTestfile.cmake").write_text(self.ctest)
        (self.build / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={src or self.src}\n")
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("TQLLM_", "FITQ_", "INKLING2_", "CTEST_"))}
        r = subprocess.run(["bash", str(GATE), "--build", str(self.build)], capture_output=True, text=True,
                           env=dict(clean, PATH=f"{self.d}/bin:{os.environ['PATH']}", **env))
        self.assertNotIn("Traceback", r.stderr)
        return r.returncode, r.stdout

    def assertUnlisted(self, name, message, *args, **kw):
        rc, out = self.gate(*args, **kw)
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, rf"UNLISTED {name}: .*{message}")

    def test_all_run(self):
        self.add("plain", "echo /src/no-skips/a.py: warning")
        self.add("model", "echo ok", reads("TQLLM_TEST_MODEL", "TQLLM_EXTRA", "TQLLM_KNOB"))
        rc, out = self.gate(TQLLM_TEST_MODEL="/m.gguf")
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"^GATE \S+ \S+ \(RTX 3090\) passed 2/2 \| model tests 1: model=run")

    def test_skip_of_a_test_that_reads_no_model(self):
        self.add("plain", "echo 'plain: skipped (no such tool)'; exit 77")
        self.assertUnlisted("plain", "no such tool")

    def test_skip_without_a_message(self):
        self.add("plain", "exit 77")
        self.assertUnlisted("plain", "no message")

    def test_disabled_test(self):
        self.add("plain", "echo ok", props="DISABLED TRUE")
        self.assertUnlisted("plain", "")

    def test_model_variable_the_script_has_never_heard_of(self):
        self.add("fresh", "echo ok", reads("TQLLM_NEW_MODEL"))
        self.assertUnlisted("fresh", "no-model: TQLLM_NEW_MODEL not set")
        self.assertEqual(self.gate(TQLLM_NEW_MODEL="/m.gguf")[0], 0)

    def test_one_of_two_model_variables(self):
        self.add("two", "echo ok", reads("TQLLM_NEW_MODEL", "TQLLM_TEST_MODEL"))
        self.assertUnlisted("two", "TQLLM_NEW_MODEL not set", TQLLM_TEST_MODEL="/m.gguf")

    def test_part_of_a_passing_test_skipped(self):
        # after 4 KB of output: ctest keeps the first 1 KB of a passed test unless told otherwise
        self.add("part", "i=0; while [ $i -lt 100 ]; do echo 'a line of forty characters, all of it fine'; i=$((i+1)); done\n"
                         "echo 'real folder check skipped'")
        self.assertUnlisted("part", "real folder check skipped")

    def test_unittest_reason(self):
        t = self.src / "tests" / "test_x.py"
        t.write_text("import unittest\nclass X(unittest.TestCase):\n    @unittest.skip('node not installed')\n"
                     "    def test_a(self): pass\nunittest.main()\n")
        self.ctest += f'add_test(x "{sys.executable}" "{t}")\n'
        self.assertUnlisted("x", "node not installed")

    def test_listed_skip(self):
        self.add("volta", "echo 'SKIP (for sm < 80)'; exit 77")
        entry = "volta | sm>=80 | for sm < 80 | Volta kernels\n"
        rc, out = self.gate(entry)
        self.assertEqual(rc, 0, out)
        self.assertIn("listed   volta: Volta kernels", out)
        self.assertUnlisted("volta", "for sm < 80", entry.replace("for sm < 80", "no device"))  # skipped for another reason
        self.gpu("Tesla V100, 7.0")  # the card the test is for
        self.assertUnlisted("volta", "for sm < 80", entry)

    def test_listed_checkout_and_gpu_count(self):
        self.add("tree", "echo 'skipped (not a git checkout)'; exit 77")
        self.add("split", "echo 'skip: needs two GPUs'; exit 77")
        entries = "tree | no-git | not a git checkout | reads git\nsplit | gpus<2 | two GPUs | needs two GPUs\n"
        self.assertEqual(self.gate(entries)[0], 0)
        (self.src / ".git").mkdir()
        self.assertUnlisted("tree", "not a git checkout", entries)
        self.gpu("RTX 3090, 8.6", "RTX 3090, 8.6")
        self.assertUnlisted("split", "two GPUs", entries)

    def test_entry_without_a_reason(self):
        self.add("plain", "echo skipped; exit 77")
        self.assertEqual(self.gate("plain | - | skipped\n")[0], 1)

    def test_unknown_variable(self):
        self.add("plain", "echo ok", reads("TQLLM_KNOB").replace('("', '(fast ? "TQLLM_FORGOTTEN" : "'))
        rc, out = self.gate()
        self.assertEqual(rc, 1, out)
        self.assertIn("UNKNOWN VARIABLE TQLLM_FORGOTTEN", out)

    def test_failure(self):
        self.add("plain", "exit 1")
        rc, out = self.gate()
        self.assertEqual(rc, 1, out)
        self.assertIn("passed 0/1 failed plain |", out)

    def test_this_repository(self):
        """gate.env.example has every variable the tests read, and gate_skips.txt names registered tests only"""
        self.add("plain", "echo ok")
        rc, out = self.gate(src=REPO)
        self.assertEqual(rc, 0, out)
        cmake = (REPO / "CMakeLists.txt").read_text()
        entries = [l.split(" | ")[0] for l in (REPO / "tools" / "gate_skips.txt").read_text().splitlines() if l and l[0] != "#"]
        self.assertGreater(len(entries), 0)
        self.assertEqual([n for n in entries if n != "*" and not re.search(rf"NAME {re.escape(n)}\s", cmake)], [])


if __name__ == "__main__":
    unittest.main()
