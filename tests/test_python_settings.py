import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from tqllm import settings  # noqa: E402


class Settings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = os.environ.get("TQLLM_HOME")
        os.environ["TQLLM_HOME"] = self.tmp.name

    def tearDown(self):
        if self.saved is None:
            os.environ.pop("TQLLM_HOME", None)
        else:
            os.environ["TQLLM_HOME"] = self.saved
        self.tmp.cleanup()

    def write(self, text):
        settings.path().write_text(text)

    def test_keys(self):
        self.assertEqual(settings.KEYS, ("model", "drafter", "draft_vocab", "context"))

    def test_path_home(self):
        self.assertEqual(settings.path(), Path(self.tmp.name) / "settings.yaml")

    def test_path_xdg(self):
        os.environ.pop("TQLLM_HOME")
        os.environ["XDG_CONFIG_HOME"] = str(Path(self.tmp.name) / "xdg")
        self.assertEqual(settings.path(), Path(self.tmp.name) / "xdg" / "tqllm" / "settings.yaml")

    def test_path_default(self):
        os.environ.pop("TQLLM_HOME")
        os.environ.pop("XDG_CONFIG_HOME", None)
        self.assertEqual(settings.path(), Path.home() / ".config" / "tqllm" / "settings.yaml")

    def test_read_missing(self):
        self.assertEqual(settings.read(), {})

    def test_read_empty(self):
        self.write("")
        self.assertEqual(settings.read(), {})

    def test_read_values(self):
        self.write("model: Qwen/Qwen3-8B-Q4.gguf\ndrafter: ''\n")
        self.assertEqual(settings.read(), {"model": "Qwen/Qwen3-8B-Q4.gguf"})

    def test_read_unknown_key(self):
        self.write("model: a/b/c.gguf\nseed: 1\n")
        with self.assertRaises(SystemExit) as caught:
            settings.read()
        self.assertIn("seed", str(caught.exception))

    def test_read_not_mapping(self):
        self.write("- a\n- b\n")
        with self.assertRaises(SystemExit):
            settings.read()

    def test_read_not_text(self):
        self.write("model: 5\n")
        with self.assertRaises(SystemExit):
            settings.read()

    def test_read_broken_yaml(self):
        self.write("model: [a, b\n")
        with self.assertRaises(SystemExit) as caught:
            settings.read()
        self.assertIn("is broken YAML", str(caught.exception))
        self.assertIn("line 2", str(caught.exception))

    def test_read_context(self):
        self.write("model: a/b/c.gguf\ncontext: 65536\n")
        self.assertEqual(settings.read(), {"model": "a/b/c.gguf", "context": 65536})

    def test_read_context_alone(self):
        self.write("context: 1024\n")
        self.assertEqual(settings.read(), {"context": 1024})

    def test_read_context_not_whole(self):
        for text in ("context: 1023\n", "context: 1.5\n", "context: true\n", "context: big\n"):
            self.write(text)
            with self.assertRaises(SystemExit) as caught:
                settings.read()
            self.assertEqual(str(caught.exception), f"tqllm: {settings.path()} key 'context' is not a whole number of 1024 or more.")

    def test_template_active(self):
        text = settings.TEMPLATE
        for line in text.splitlines():
            if line.startswith("# ") and ": " in line:
                text = text.replace(line, line[2:], 1)
        self.write(text)
        out = settings.read()
        self.assertEqual(out["model"], "YTan2000/Qwen3.8-27B-TQ3_4S/Qwen3.8-27B-TQ3_4S.gguf")
        self.assertEqual(out["drafter"], "/home/me/models/my-drafter.gguf")
        self.assertEqual(out["draft_vocab"], "/home/me/models/atx_65536.txt")
        self.assertEqual(out["context"], 65536)

    def test_template_explains_without_looking_like_a_setting(self):
        # a reader who removes every # must get each key once: the explaining lines carry no "key: value"
        lines = [l for l in settings.TEMPLATE.splitlines() if l.startswith("# ") and ": " in l]
        self.assertEqual([l.split(":", 1)[0][2:].strip() for l in lines], list(settings.KEYS))
        for key in settings.KEYS:
            self.assertEqual(sum(1 for l in lines if l.startswith(f"# {key}:")), 1, key)

    def test_read_drafter_without_model(self):
        self.write("drafter: a/b/c.gguf\n")
        with self.assertRaises(SystemExit):
            settings.read()

    def test_pair_repo(self):
        self.assertEqual(settings.pair("a/b/sub/x.gguf"), ("a/b", "sub/x.gguf"))
        self.assertEqual(settings.pair("a/b/x.gguf"), ("a/b", "x.gguf"))

    def test_pair_absolute(self):
        file = Path(self.tmp.name) / "m.gguf"
        file.write_text("x")
        self.assertEqual(settings.pair(str(file)), (None, str(file)))

    def test_pair_absolute_missing(self):
        with self.assertRaises(SystemExit):
            settings.pair(str(Path(self.tmp.name) / "no.gguf"))

    def test_pair_short(self):
        with self.assertRaises(SystemExit):
            settings.pair("Qwen/Qwen3")

    def test_create(self):
        file = settings.create()
        self.assertTrue(file.is_file())
        self.assertEqual(file.read_text(), settings.TEMPLATE)
        self.write("model: a/b/c.gguf\n")
        self.assertEqual(settings.create(), settings.path())
        self.assertEqual(settings.read(), {"model": "a/b/c.gguf"})


if __name__ == "__main__":
    unittest.main()
