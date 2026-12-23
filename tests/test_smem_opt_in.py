"""A kernel's shared memory opt-in belongs to one GPU, so no launcher may guard it with a plain static: the first GPU
would opt in, and every launch on the next one fails. Use tqllm_dev::PerDevice (src/core/common.cuh)."""
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
CALL = re.compile(r"set_dyn_smem\(|cudaFuncAttributeMaxDynamicSharedMemorySize")
GUARD = re.compile(r"\bstatic\s+(?:const\s+)?(?:bool|int|size_t|auto)\s+(\w+)\s*(?:=|;|\{)")


def bad_guards(text):
    """Line numbers of plain static guards whose own statement, or the `if` right after it, makes an opt-in."""
    out = []
    for m in GUARD.finditer(text):
        name, rest = m.group(1), text[m.end():]
        depth, end = 0, len(rest)
        for i, c in enumerate(rest):
            depth += (c in "({[") - (c in ")}]")
            if c == ";" and depth <= 0:
                end = i
                break
        statement, after = rest[:end], rest[end + 1:end + 400]
        used = re.match(r"[^;{}]*\bif\s*\([^{;]*\b" + name + r"\b", after)
        if CALL.search(statement) or (used and CALL.search(after)):
            out.append(text.count("\n", 0, m.start()) + 1)
    return out


class SmemOptIn(unittest.TestCase):
    def test_finds_the_bad_forms(self):
        self.assertEqual(bad_guards('static bool attr = false;\nif (!attr) { set_dyn_smem(k, 1, "k"); attr = true; }'), [1])
        self.assertEqual(bad_guards('static const bool a = [] { set_dyn_smem(k, 1, "k"); return true; }();'), [1])
        self.assertEqual(bad_guards('static const bool a = (set_dyn_smem(k, 1, "k"), true);'), [1])
        self.assertEqual(bad_guards('static int have = 0;\nif (n > have) { set_dyn_smem(k, n, "k"); have = n; }'), [1])

    def test_allows_the_helper(self):
        self.assertEqual(bad_guards('static tqllm_dev::PerDevice o;\no.once([] { set_dyn_smem(k, 1, "k"); });'), [])

    def test_source_tree(self):
        bad = []
        for p in sorted((ROOT / "src").rglob("*")):
            if p.suffix in {".cu", ".cuh", ".inc", ".cpp", ".hpp"}:
                bad += [f"{p.relative_to(ROOT)}:{n}" for n in bad_guards(p.read_text(errors="replace"))]
        self.assertFalse(bad, "guard the opt-in with tqllm_dev::PerDevice:\n  " + "\n  ".join(bad))


if __name__ == "__main__":
    unittest.main()
