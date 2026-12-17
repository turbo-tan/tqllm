"""No new hard-coded memory sizes in the Qwen4 engine and the shared expert code (owner 12-17, #241).

A fixed byte threshold (e.g. `device_free_bytes() > size_t(1024) << 20`) is tuned on one card and falls off a cliff on
another: a 1 GB floor put every K/V page in host memory on a 16 GB card (decode 248 -> 35 tok/s). Sizes come from the
memory plan (model shape, context, sequences, measured needs) instead. Existing literals are counted per file in
tests/byte_literal_allowlist.txt; a file may only go down: more literals than listed fails, and so does a count that is
now higher than the file holds (lower the number when you remove one).
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_files import repo_files  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ALLOW = REPO / "tests" / "byte_literal_allowlist.txt"
SCOPE = ("src/models/qwen/qwen4exp/", "src/experts/")
EXT = (".cpp", ".cu", ".cuh", ".hpp", ".h", ".inc")
# size_t(512) << 20, (size_t(1) << 30), 512 * kMiB, 2 * kGiB, 1024ull << 20, uint64_t(512) << 20
LITERAL = re.compile(r"\b(?:size_t|uint64_t)\(\s*\d+\s*\)\s*<<\s*(?:20|30)\b|\b\d+\s*(?:u?ll|u|ul)?\s*<<\s*(?:20|30)\b|\b\d+\s*\*\s*k[MG]iB\b")
COMMENT = re.compile(r"//.*$")


def counts():
    out = {}
    for f in repo_files(REPO):
        if not f.startswith(SCOPE) or not f.endswith(EXT):
            continue
        n = sum(len(LITERAL.findall(COMMENT.sub("", line))) for line in (REPO / f).read_text(errors="replace").splitlines())
        if n:
            out[f] = n
    return out


def allowed():
    out = {}
    if ALLOW.exists():
        for line in ALLOW.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                f, n = line.split()[:2]
                out[f] = int(n)
    return out


class NoByteLiterals(unittest.TestCase):
    def test_only_shrinks(self):
        have, allow = counts(), allowed()
        grew = sorted(f"  {f}: {n} (allowed {allow.get(f, 0)})" for f, n in have.items() if n > allow.get(f, 0))
        stale = sorted(f"  {f}: allowed {n}, has {have.get(f, 0)}" for f, n in allow.items() if have.get(f, 0) < n)
        self.assertFalse(grew, "new hard-coded memory sizes (derive them from the memory plan, see this file's doc):\n" + "\n".join(grew))
        self.assertFalse(stale, "lower these counts in tests/byte_literal_allowlist.txt:\n" + "\n".join(stale))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--list":
        for f, n in sorted(counts().items()):
            print(f, n)
    else:
        unittest.main()
