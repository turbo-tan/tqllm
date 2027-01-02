import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from tqllm import cli, settings  # noqa: E402

REAL_TMP = os.path.realpath(tempfile.gettempdir())  # a Mac's /var is a link to /private/var; settings.pair() keeps the real path


class Settings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=REAL_TMP)
        patch = mock.patch.dict(os.environ, {"TQLLM_HOME": self.tmp.name})
        patch.start()
        self.addCleanup(patch.stop)  # XDG_CONFIG_HOME and TQLLM_HOME go back as they were
        self.addCleanup(self.tmp.cleanup)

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
        for platform, model, drafter in (
                ("linux", f"{cli.MUSE_X_REPO}/{cli.MUSE_M}", f"{cli.MUSE_REPO}/{cli.MUSE_DRAFTER}"),
                ("darwin", f"{cli.MLX_REPO}/{cli.MODEL}", f"{cli.MLX_REPO}/{cli.DRAFTER}")):  # Metal cannot load the TQX file
            with self.subTest(platform):
                text = settings.template(platform)
                for line in text.splitlines():
                    if line.startswith("# ") and ": " in line:
                        text = text.replace(line, line[2:], 1)
                self.write(text)
                self.assertEqual(settings.read(), {"model": model, "drafter": drafter, "context": 65536,
                                                   "draft_vocab": "/home/me/models/atx_65536.txt"})

    def test_template_explains_without_looking_like_a_setting(self):
        # a reader who removes every # must get each key once: the explaining lines carry no "key: value"
        lines = [l for l in settings.template().splitlines() if l.startswith("# ") and ": " in l]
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
        self.assertEqual(file.read_text(), settings.template())
        self.write("model: a/b/c.gguf\n")
        self.assertEqual(settings.create(), settings.path())
        self.assertEqual(settings.read(), {"model": "a/b/c.gguf"})


class LinuxOptions(unittest.TestCase):
    """The command line wins over settings.yaml, one option at a time (python/tqllm/cli.py)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=REAL_TMP)
        patch = mock.patch.dict(os.environ, {"TQLLM_HOME": self.tmp.name})
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name) / "models"
        d.mkdir()
        self.model, self.drafter, self.vocab = d / "m.gguf", d / "d.gguf", d / "v.txt"
        for f in (self.model, self.drafter, self.vocab):
            f.write_text("x")
        self.asked = []

    def fake(self, files):
        self.asked += files

    def write(self, text):
        settings.path().write_text(text)

    def command(self, args, **kw):
        return cli.linux_command(args, vram=24, download=self.fake, **kw)

    def test_drafter_option_wins_over_the_file(self):
        self.write(f"model: {self.model}\ndrafter: {self.drafter}\ndraft_vocab: {self.vocab}\n")
        for args in (["-md", "/x.gguf"], ["-md=/x.gguf"], ["--model-draft", "/x.gguf"]):
            self.asked.clear()
            c = self.command(args)
            self.assertEqual(sum(a in ("-md", "--model-draft") or a.startswith(("-md=", "--model-draft=")) for a in c), 1, args)
            self.assertEqual(cli.option(c, "-md") or cli.option(c, "--model-draft"), "/x.gguf", args)
            self.assertEqual(self.asked, [(None, str(self.model))], args)  # the file's drafter is not downloaded
            self.assertNotIn("--draft-vocab", c, args)

    def test_draft_vocab_option_alone(self):
        self.write(f"model: {self.model}\ndrafter: {self.drafter}\ndraft_vocab: {self.vocab}\n")
        c = self.command(["--draft-vocab", "/v.txt"])
        self.assertEqual(c.count("--draft-vocab"), 1)
        self.assertEqual(c[c.index("--draft-vocab") + 1], "/v.txt")
        self.assertEqual(self.asked, [(None, str(self.model)), (None, str(self.drafter))])

    def test_flash_next_context(self):
        self.write("context: 40000\n")
        c = self.command(["--flash-next"])
        self.assertEqual(c[c.index("--context") + 1], "40000")
        self.write("")
        c = self.command(["--flash-next"])
        self.assertEqual(c[c.index("--context") + 1], "32768")

    def test_model_option_does_not_read_the_file(self):
        self.write("model: [\n")
        c = self.command(["--model", "/m.gguf"])
        self.assertEqual(c[c.index("--model") + 1], "/m.gguf")
        self.assertEqual(self.asked, [])


class SettingsAndMenu(unittest.TestCase):
    """settings.yaml names the model of the numbered menu and of the Mac serve (python/tqllm/cli.py)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=REAL_TMP)
        patch = mock.patch.dict(os.environ, {"TQLLM_HOME": self.tmp.name})
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)
        self.d = cli.models_dir()
        self.d.mkdir(parents=True)
        self.asked = []

    def write(self, text):
        settings.path().write_text(text)

    def fake(self, files):
        self.asked += files

    def cache(self, *names):
        """Placeholder model files in the models folder, as the picker's cache scan sees them."""
        for n in names:
            (self.d / n).write_text("x")

    def settings_files(self, model="C-7B.gguf"):
        """settings.yaml naming three files of this disk: the model, its drafter and its vocabulary."""
        for n in (model, "C-7B-DFlash2.gguf", "v.txt"):
            (self.d / n).write_text("x")
        self.write(f"model: {self.d / model}\ndrafter: {self.d / 'C-7B-DFlash2.gguf'}\ndraft_vocab: {self.d / 'v.txt'}\n")

    def picker(self, answers=("",), mac=True):
        out, asked = io.StringIO(), []
        it = iter(answers)
        a = cli.choose_model([], mac, ask=lambda p: (asked.append(p), next(it))[1], out=out, tty=True)
        return a, out.getvalue(), asked

    def test_menu_preselects_the_file_model_and_enter_uses_it(self):
        self.cache("A-7B.gguf", "B-7B.gguf")
        self.settings_files()
        a, text, asked = self.picker()
        self.assertEqual(asked, ["choose a model [4]: "])  # the file's model is the default line, not the last pick
        self.assertIn("4) the default: C-7B.gguf", text)
        self.assertEqual(a, [])  # the file's model, drafter and vocabulary are used as they are
        self.assertEqual(cli.last_choice(), "default")

    def test_menu_of_a_cached_file_model_keeps_its_number_and_returns_nothing(self):
        self.cache("A-7B.gguf", "B-7B.gguf")
        self.settings_files()
        a, text, asked = self.picker(("3",))
        self.assertEqual(asked, ["choose a model [4]: "])  # the cached line keeps its number
        self.assertIn("3) C-7B.gguf", text)
        self.assertEqual(a, [])
        self.assertEqual(cli.last_choice(), str(self.d / "C-7B.gguf"))

    def test_menu_of_the_file_model_through_a_linked_folder_returns_nothing(self):
        """The models folder reached through a symbolic link, as every temporary folder on a Mac (/var is /private/var): the
        file names the model by its real path, the cache by the linked one; picking it must still use the file's drafter and
        vocabulary (4.0 Mac run, 2027-01-02)."""
        real = Path(self.tmp.name) / "real"
        real.mkdir()
        link = Path(self.tmp.name) / "link"
        link.symlink_to(real, target_is_directory=True)
        with mock.patch.dict(os.environ, {"TQLLM_HOME": str(link)}):
            self.d = cli.models_dir()
            self.d.mkdir(parents=True)
            self.cache("A-7B.gguf", "B-7B.gguf")
            self.settings_files()
            d = real / "models"  # the real paths, as settings.pair() keeps them
            self.write(f"model: {d / 'C-7B.gguf'}\ndrafter: {d / 'C-7B-DFlash2.gguf'}\ndraft_vocab: {d / 'v.txt'}\n")
            a, text, asked = self.picker(("3",))
            self.assertIn("3) C-7B.gguf", text)
            self.assertEqual(a, [])
            a = cli.serve_args(a, ram=48, download=self.fake, exists=lambda r, f: True)
            self.assertEqual(a[a.index("-md") + 1], str(d / "C-7B-DFlash2.gguf"))
            self.assertEqual(a[a.index("--draft-vocab") + 1], str(d / "v.txt"))

    def test_menu_typed_number_is_that_model(self):
        self.cache("A-7B.gguf", "B-7B.gguf")
        self.settings_files()
        a, text, asked = self.picker(("1",))
        self.assertEqual(asked, ["choose a model [4]: "])
        self.assertEqual(a, ["--model", str(self.d / "A-7B.gguf")])
        self.assertEqual(cli.last_choice(), str(self.d / "A-7B.gguf"))

    def test_menu_of_the_last_pick_is_the_file_model_all_the_same(self):
        self.cache("A-7B.gguf", "B-7B.gguf")
        self.settings_files()
        cli.remember(str(self.d / "A-7B.gguf"))
        a, text, asked = self.picker()
        self.assertEqual(asked, ["choose a model [4]: "])  # the remembered pick does not move the default line
        self.assertIn("4) the default: C-7B.gguf", text)
        self.assertEqual(a, [])

    def test_mac_pull_fetches_the_files_of_the_file(self):
        self.settings_files()
        with mock.patch.object(cli, "fetch", self.fake), mock.patch.object(cli, "plan") as plan, \
                mock.patch.object(cli.sys, "platform", "darwin"), mock.patch.object(cli.platform, "machine", lambda: "arm64"):
            self.assertEqual(cli.main(["pull"]), 0)
        plan.assert_not_called()
        self.assertEqual(self.asked, [(None, str(self.d / "C-7B.gguf")), (None, str(self.d / "C-7B-DFlash2.gguf")),
                                      (None, str(self.d / "v.txt"))])

    def test_mac_serve_uses_the_drafter_and_vocabulary_of_the_file(self):
        self.settings_files()
        a = cli.serve_args([], ram=48, download=self.fake, exists=lambda r, f: True)
        self.assertEqual((a.count("--model"), a.count("-md"), a.count("--draft-vocab")), (1, 1, 1))
        self.assertEqual(a[a.index("--model") + 1], str(self.d / "C-7B.gguf"))
        self.assertEqual(a[a.index("-md") + 1], str(self.d / "C-7B-DFlash2.gguf"))
        self.assertEqual(a[a.index("--draft-vocab") + 1], str(self.d / "v.txt"))
        self.assertEqual(self.asked, [])  # all three are on this disk

    def test_mac_serve_downloads_the_repo_files_of_the_file(self):
        self.write("model: a/b/M.gguf\ndrafter: c/d/D.gguf\ndraft_vocab: e/f/v.txt\n")
        a = cli.serve_args([], ram=48, download=self.fake, exists=lambda r, f: True)
        self.assertEqual(self.asked, [("a/b", "M.gguf"), ("c/d", "D.gguf"), ("e/f", "v.txt")])
        self.assertEqual((a.count("--model"), a.count("-md"), a.count("--draft-vocab")), (1, 1, 1))
        self.assertEqual(a[a.index("--model") + 1], str(self.d / "M.gguf"))
        self.assertEqual(a[a.index("-md") + 1], str(self.d / "D.gguf"))
        self.assertEqual(a[a.index("--draft-vocab") + 1], str(self.d / "v.txt"))


if __name__ == "__main__":
    unittest.main()
