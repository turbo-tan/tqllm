"""docs/reference/kernels.html matches the source tree: every file it names exists, and every folder with .cu kernels is
on the map."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_files import repo_files  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def map_files(text):
    prefix = dict(re.findall(r"\b([A-Z]) = '(src/[\w/]+/)'", text))
    return {prefix.get(p, "") + f for p, f in re.findall(r"(?:\b([A-Z]) \+ )?'([\w/]+\.(?:cu|cuh|cpp|hpp))'", text)}


class KernelMap(unittest.TestCase):
    def setUp(self):
        self.named = map_files((REPO / "docs/reference/kernels.html").read_text())

    def test_named_files_exist(self):
        self.assertGreater(len(self.named), 50, "the map's file list was not read")
        self.assertEqual(sorted(f for f in self.named if not (REPO / f).is_file()), [])

    def test_every_kernel_folder_is_on_the_map(self):
        folders = {f.rsplit("/", 1)[0] for f in repo_files(REPO) if f.startswith("src/") and f.endswith(".cu")}
        self.assertEqual(sorted(folders - {f.rsplit("/", 1)[0] for f in self.named}), [])


if __name__ == "__main__":
    unittest.main()
