"""tools/check_tree.py catches each rule it claims (synthetic inputs, no repository state)."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("check_tree", Path(__file__).resolve().parents[1] / "tools" / "check_tree.py")
ct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ct)


def issues(name, text, ascii_ok=()):
    return ct.check_file(name, text.encode("utf-8"), set(ascii_ok))


class CheckTree(unittest.TestCase):
    def test_source_archive_skips(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root, ct.ROOT = ct.ROOT, Path(d)
            try:
                self.assertEqual(ct.main([]), 77)
            finally:
                ct.ROOT = root

    def test_clean_file_passes(self):
        self.assertEqual(issues("src/a.cpp", "int x = 1;\n"), [])

    def test_trailing_whitespace(self):
        self.assertTrue(any("trailing whitespace" in b for b in issues("src/a.cpp", "int x;  \n")))

    def test_final_newline(self):
        self.assertTrue(any("no newline" in b for b in issues("src/a.cpp", "int x;")))

    def test_cr_line_endings(self):
        self.assertTrue(any("CR line endings" in b for b in issues("src/a.cpp", "int x;\r\n")))

    def test_tab_in_code(self):
        self.assertTrue(any("tab" in b for b in issues("src/a.cpp", "\tint x;\n")))

    def test_non_ascii_in_code_and_allowlist(self):
        self.assertTrue(any("non-ASCII" in b for b in issues("src/a.cpp", "// a " + chr(0x2014) + " b\n")))
        self.assertEqual(issues("tests/t.py", "s = 'caf" + chr(0xE9) + "'\n", ascii_ok={"tests/t.py"}), [])

    def test_markdown_may_use_unicode(self):
        self.assertEqual(issues("docs/a.md", "a " + chr(0x2014) + " b\n"), [])


if __name__ == "__main__":
    unittest.main()
