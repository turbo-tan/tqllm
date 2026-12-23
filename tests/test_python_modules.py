"""check_python_modules.py, and that every ctest that imports NumPy or gguf waits for it."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_python_modules import message, missing  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
IMPORT = re.compile(r"^\s*(?:import|from) (?:numpy|gguf)\b", re.M)


class PythonModules(unittest.TestCase):
    def test_names_what_is_missing(self):
        self.assertEqual(missing(find=lambda n: None if n == "gguf" else object()), ["gguf"])
        self.assertEqual(missing(find=lambda n: object()), [])
        text = message(["numpy", "gguf"], "/x/python3")
        self.assertIn("/x/python3 -m pip install numpy gguf", text)

    def test_every_test_that_imports_them_waits_for_the_check(self):
        cmake = (REPO / "CMakeLists.txt").read_text()
        waiting = set(re.search(r"set\(PYTHON_MODULE_TESTS ([^)]*)\)", cmake).group(1).split())
        need = set()
        for name, command in re.findall(r"add_test\(NAME (\S+) COMMAND python3 ([^\n]*)", cmake):
            script = re.search(r"([\w-]+\.py)", command).group(1)
            path = REPO / "tests" / script
            if path.is_file() and IMPORT.search(path.read_text()):
                need.add(name)
        self.assertEqual(need - waiting, set(), "add these tests to PYTHON_MODULE_TESTS in CMakeLists.txt")


if __name__ == "__main__":
    unittest.main()
