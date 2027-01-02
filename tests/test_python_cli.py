import contextlib
import io
import json
"""The `tqllm` command (python/tqllm/cli.py) without a server binary or network: defaults, file choice, agent env."""
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from tqllm import cli, settings  # noqa: E402

REAL_TMP = os.path.realpath(tempfile.gettempdir())  # a Mac's /var is a link to /private/var; settings.pair() keeps the real path


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=REAL_TMP)
        self.saved = os.environ.get("TQLLM_HOME")
        os.environ["TQLLM_HOME"] = self.tmp.name
        self.asked = []

    def tearDown(self):
        if self.saved is None:
            os.environ.pop("TQLLM_HOME", None)
        else:
            os.environ["TQLLM_HOME"] = self.saved
        self.tmp.cleanup()

    def fake(self, files):
        self.asked += files

    @staticmethod
    def published(repo, f):
        return f != cli.TQ_L_QSA

    def test_large_mac_gets_mlx_model_and_drafter(self):
        a = cli.serve_args(["--port", "8080"], ram=48, download=self.fake, exists=self.published)
        self.assertEqual(self.asked, [(cli.MLX_REPO, cli.MODEL), (cli.MLX_REPO, cli.DRAFTER)])
        self.assertTrue(a[a.index("--model") + 1].endswith(cli.MODEL))
        self.assertTrue(a[a.index("-md") + 1].endswith(cli.DRAFTER))
        self.assertIn("--port", a)
        self.assertEqual(a[a.index("--context") + 1], "65536")

    def test_small_mac_gets_tq_l(self):
        cli.serve_args([], ram=32, download=self.fake, exists=self.published)
        self.assertEqual(self.asked[0], (cli.TQ_REPO, cli.TQ_L))

    def test_qsa_flag_picks_qsa_file_and_is_not_passed_on(self):
        a = cli.serve_args(["--qsa"], ram=64, download=self.fake, exists=self.published)
        self.assertEqual(self.asked[0], (cli.MLX_REPO, cli.MODEL_QSA))
        self.assertNotIn("--qsa", a)

    def test_qsa_from_is_passed_on(self):
        a = cli.serve_args(["--qsa-from", "off"], ram=64, download=self.fake, exists=self.published)
        self.assertEqual(a[a.index("--qsa-from") + 1], "off")

    def test_given_model_and_context_are_kept(self):
        a = cli.serve_args(["--model", "/Qwen_Qwen3.8-27b-Q4_K_M.gguf", "--context", "8192"], ram=48, download=self.fake, exists=self.published)
        self.assertEqual(self.asked, [(cli.MLX_REPO, cli.DRAFTER)])
        self.assertEqual(a.count("--model"), 1)
        self.assertEqual(a[a.index("--context") + 1], "8192")

    def test_given_model_folder_gets_no_default_drafter(self):
        # a checkpoint folder (Inkling-2-Mini) is not a Qwen3.8-27B GGUF: the Qwen DFlash2 drafter would be refused
        a = cli.serve_args(["--model", self.tmp.name], ram=48, download=self.fake, exists=self.published)
        self.assertEqual(self.asked, [])
        self.assertNotIn("-md", a)
        a = cli.serve_args(["--model=" + self.tmp.name], ram=48, download=self.fake, exists=self.published)
        self.assertNotIn("-md", a)

    def test_other_gguf_gets_no_27b_drafter(self):
        # the Qwen3.8-27B drafter was added to every GGUF: tqserve on a Mac ended after loading Qwen4 with it
        for m in ("/m/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "/m/Qwen3.5-9B-Q4_K_M.gguf", "/Qwen3.8-27B/other.gguf"):
            a = cli.serve_args(["--model", m], ram=48, download=self.fake, exists=self.published)
            self.assertEqual((self.asked, "-md" in a), ([], False), m)

    def test_mac_picker_gives_qwen4_no_gguf_drafter(self):
        d = cli.models_dir(); d.mkdir(parents=True, exist_ok=True)
        e = {"name": "Qwen4-35B-A3B-UD-IQ4_XS.gguf", "path": d / "Qwen4-35B-A3B-UD-IQ4_XS.gguf", "size": 1,
             "drafter": d / "Qwen4-35B-A3B-DFlash2-Q8_0.gguf"}
        self.assertNotIn("-md", cli.pick_args(e, True))
        self.assertIn("-md", cli.pick_args(e, False))  # Linux reads it
        e["drafter"] = d / "Qwen4-35B-A3B-DFlash2"
        self.assertIn("-md", cli.pick_args(e, True))  # the MLX folder

    def test_present_files_are_not_downloaded(self):
        d = cli.models_dir(); d.mkdir(parents=True)
        for f in (cli.MODEL, cli.DRAFTER): (d / f).write_bytes(b"x")
        cli.fetch([(cli.MLX_REPO, cli.MODEL), (cli.MLX_REPO, cli.DRAFTER)])  # no network, no import needed

    def test_claude_gets_the_served_model(self):
        # a model name left in the shell (e.g. ANTHROPIC_MODEL=qwen3.5-4b) must not reach tqLLM's server
        e = cli.agent_env("claude", 9000, env={"ANTHROPIC_MODEL": "qwen3.5-4b-instruct"}, model="tqllm")
        for k in ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL"):
            self.assertEqual(e[k], "tqllm")
        # ~/.claude/settings.json's env block outranks the process env: tqllm passes its values with --settings
        args = cli.agent_args("claude", ["-p", "hi"], "tqllm", 8086)
        self.assertEqual(args[0], "--settings")
        st = json.loads(args[1])
        self.assertEqual(st["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8086")
        self.assertEqual(st["env"]["ANTHROPIC_MODEL"], "tqllm")
        self.assertEqual(st["model"], "tqllm")
        self.assertNotIn("CLAUDE_CODE_AUTO_COMPACT_WINDOW", st["env"])
        st = json.loads(cli.agent_args("claude", [], "tqllm", 8086, 65536)[1])
        self.assertEqual(st["env"]["CLAUDE_CODE_AUTO_COMPACT_WINDOW"], "65536")
        self.assertEqual(args[2:], ["--model", "tqllm", "-p", "hi"])
        self.assertEqual(cli.agent_args("claude", ["--model", "x", "--settings", "s.json"], "tqllm", 8086), ["--model", "x", "--settings", "s.json"])

    def test_foreign_server_on_the_port(self):
        self.assertEqual(cli.tqllm_model(8086, "claude", served=lambda p: ("tqllm", "tqllm")), "tqllm")
        with self.assertRaises(SystemExit) as c:
            cli.tqllm_model(8086, "claude", served=lambda p: ("qwen3.5-4b-instruct", "llamacpp"))
        self.assertIn("not tqLLM's server", str(c.exception))
        self.assertIn("qwen3.5-4b-instruct", str(c.exception))
        with self.assertRaises(SystemExit):
            cli.tqllm_model(8086, "claude", served=lambda p: None)

    def test_agent_env(self):
        e = cli.agent_env("claude", 9000, env={})
        self.assertEqual(e["ANTHROPIC_BASE_URL"], "http://127.0.0.1:9000")
        e = cli.agent_env("codex", 9000, env={})
        self.assertEqual(e["OPENAI_BASE_URL"], "http://127.0.0.1:9000/v1")
        with self.assertRaises(SystemExit):
            cli.agent_env("vim", 9000, env={})

    def test_unknown_command(self):
        with self.assertRaises(SystemExit):
            cli.main(["frobnicate"])

    def test_no_command_serves_in_the_background(self):  # owner 11-09: plain `tqllm` serves, detached; --foreground stays
        started, execs = [], []
        orig = cli.ensure_server, cli.server_command, cli.os.execvp
        cli.ensure_server = lambda port, start: started.append(port) or True
        cli.server_command = lambda rest, mac, native: execs.append(list(rest)) or ["true"]
        class Exec(Exception): pass
        def execvp(f, a): raise Exec()  # the real one never returns
        cli.os.execvp = execvp
        try:
            self.assertEqual(cli.main([]), 0)
            self.assertEqual(cli.main(["--qsa", "--port", "9001"]), 0)
            with self.assertRaises(Exec): cli.main(["serve", "--foreground", "--qsa"])
        finally:
            cli.ensure_server, cli.server_command, cli.os.execvp = orig
        self.assertEqual(started, [cli.PORT, 9001])
        self.assertEqual(execs, [["--qsa"]])  # only the foreground run built its line here; background ones build it in start
        with self.assertRaises(SystemExit):
            cli.main(["frobnicate"])


    # The model picker (#298): the cache scan, the menu in a terminal, no prompt otherwise, the remembered pick
    def mac_cache(self):
        """The real Mac cache of 12-21, with placeholder files: 3 models, each with its drafter beside it."""
        d = cli.models_dir(); d.mkdir(parents=True, exist_ok=True)
        (d / "Qwen3.8-27B-TQ_L-QSA.gguf").write_bytes(b"x" * 300)
        (d / "Qwen3.8-27B-DFlash2-MLX-4bit.gguf").write_bytes(b"x" * 30)
        for name in ("Qwen4-35B-A3B-MLX-mxfp4", "Qwen4-35B-A3B-DFlash2", "Muse-Glimmer-1.5-30B-MLX-q4",
                     "Muse-Glimmer-1.5-30B-assistant"):
            (d / name).mkdir()
            (d / name / "config.json").write_text("{}")
            (d / name / "model.safetensors").write_bytes(b"x" * 100)
        (d / ".cache" / "huggingface").mkdir(parents=True)  # hf_hub_download's bookkeeping: skipped
        (d / ".cache" / "huggingface" / "x.gguf").write_bytes(b"x")
        return d

    def picker(self, args=(), answers=("",), tty=True, mac=True):
        out, asked = io.StringIO(), []
        it = iter(answers)
        def ask(prompt):
            asked.append(prompt)
            return next(it)
        a = cli.choose_model(list(args), mac, ask=ask, out=out, tty=tty, default=cli.TQ_L_QSA)
        return a, out.getvalue(), asked

    def test_cache_scan_pairs_each_model_with_its_drafter(self):
        d = self.mac_cache()
        m = {e["name"]: e for e in cli.cached_models()}
        self.assertEqual(sorted(m), ["Muse-Glimmer-1.5-30B-MLX-q4", "Qwen3.8-27B-TQ_L-QSA.gguf", "Qwen4-35B-A3B-MLX-mxfp4"])
        self.assertEqual(m["Qwen3.8-27B-TQ_L-QSA.gguf"]["drafter"], d / "Qwen3.8-27B-DFlash2-MLX-4bit.gguf")
        self.assertEqual(m["Qwen4-35B-A3B-MLX-mxfp4"]["drafter"], d / "Qwen4-35B-A3B-DFlash2")
        self.assertEqual(m["Muse-Glimmer-1.5-30B-MLX-q4"]["drafter"], d / "Muse-Glimmer-1.5-30B-assistant")
        self.assertEqual(m["Qwen3.8-27B-TQ_L-QSA.gguf"]["size"], 300)
        self.assertEqual(m["Qwen4-35B-A3B-MLX-mxfp4"]["size"], 102)

    def test_cache_scan_split_gguf_once_and_helpers_skipped(self):
        d = cli.models_dir(); (d / "mixed").mkdir(parents=True)
        for i in (1, 2):
            (d / "mixed" / f"Qwen3.8-Flash-Next-tqLLM-0000{i}-of-00002.gguf").write_bytes(b"x" * 10)
        (d / "flashnext-tokenizer.gguf").write_bytes(b"x")
        (d / "mtp-blk48-iq4.gguf").write_bytes(b"x")
        (d / "drafters").mkdir()
        (d / cli.TQ_DRAFTER).write_bytes(b"x")
        (d / cli.TQ34S).write_bytes(b"x")
        m = {e["name"]: e for e in cli.cached_models()}
        self.assertEqual(sorted(m), [cli.TQ34S, "Qwen3.8-Flash-Next-tqLLM.gguf"])
        self.assertEqual(m["Qwen3.8-Flash-Next-tqLLM.gguf"]["size"], 20)
        self.assertEqual(m["Qwen3.8-Flash-Next-tqLLM.gguf"]["path"].name, "Qwen3.8-Flash-Next-tqLLM-00001-of-00002.gguf")
        self.assertEqual(m[cli.TQ34S]["drafter"], d / cli.TQ_DRAFTER)  # Linux layout: drafters/ subfolder
        # Linux: picking Flash-Next serves it the way --flash-next does (manifest, tokenizer, 32K)
        n = [e["name"] for e in cli.cached_models()].index("Qwen3.8-Flash-Next-tqLLM.gguf") + 1
        a = cli.choose_model([], False, ask=lambda p: str(n), out=io.StringIO(), tty=True, default=cli.TQ_S)
        self.assertEqual(a, ["--flash-next"])

    def test_symlinked_model_folder_is_listed_and_given_drafter_kept(self):
        d = self.mac_cache()
        real = Path(self.tmp.name) / "elsewhere" / "Qwen4-35B-A3B-MLX-q8"
        real.mkdir(parents=True)
        (real / "config.json").write_text("{}"); (real / "model.safetensors").write_bytes(b"x")
        (d / real.name).symlink_to(real)
        m = {e["name"]: e for e in cli.cached_models()}
        self.assertIn(real.name, m)
        self.assertEqual(m[real.name]["drafter"], d / "Qwen4-35B-A3B-DFlash2")
        # the user's own -md wins: no second one from the pick
        a, _, _ = self.picker(["-md", "/my-drafter"], answers=("3",))
        self.assertEqual(a.count("-md"), 0)
        self.assertEqual(a[:1], ["--model"])

    def test_picker_in_a_terminal_passes_model_and_drafter_and_remembers(self):
        d = self.mac_cache()
        a, text, asked = self.picker(answers=("3",))
        self.assertIn("1) Muse-Glimmer-1.5-30B-MLX-q4", text)
        self.assertIn("drafter Qwen4-35B-A3B-DFlash2", text)
        self.assertIn("4) the default: " + cli.TQ_L_QSA, text)
        self.assertEqual(asked, ["choose a model [2]: "])  # the default file is cached: preselected
        self.assertEqual(a, ["--model", str(d / "Qwen4-35B-A3B-MLX-mxfp4"), "-md", str(d / "Qwen4-35B-A3B-DFlash2")])
        # remembered: preselected and marked next time
        a2, text2, asked2 = self.picker(answers=("",))
        self.assertEqual(asked2, ["choose a model [3]: "])
        self.assertIn("Qwen4-35B-A3B-MLX-mxfp4", [l for l in text2.splitlines() if "(last used)" in l][0])
        self.assertEqual(a2, a)
        # serve_args keeps the picked drafter and adds no second one (the default DFlash2 drafter is for GGUFs only)
        s = cli.serve_args(a2, ram=48, download=self.fake, exists=self.published)
        self.assertEqual((s.count("--model"), s.count("-md"), self.asked), (1, 1, []))
        g, _, _ = self.picker(answers=("2",))
        s = cli.serve_args(g, ram=48, download=self.fake, exists=self.published)
        self.assertEqual(s.count("-md"), 1)
        self.assertEqual(s[s.index("-md") + 1], str(d / "Qwen3.8-27B-DFlash2-MLX-4bit.gguf"))

    def test_picker_default_entry_and_bad_input(self):
        self.mac_cache()
        a, text, asked = self.picker(answers=("9", "x", "4"))
        self.assertEqual(a, [])  # the default: today's serve
        self.assertEqual(len(asked), 3)
        self.assertIn("type a number from 1 to 4", text)
        self.assertEqual(cli.last_choice(), "default")
        _, _, asked = self.picker(answers=("",))
        self.assertEqual(asked, ["choose a model [4]: "])
        with self.assertRaises(SystemExit):
            self.picker(answers=("0", "0", "0"))

    def test_no_prompt_without_a_terminal_or_with_a_model(self):
        self.mac_cache()
        cli.remember(str(cli.models_dir() / "Qwen4-35B-A3B-MLX-mxfp4"))
        for args, tty in (([], False), (["--model", "/x.gguf"], True), (["--model=/x.gguf"], True), (["-m", "/x"], True),
                          (["--qsa"], True), (["--flash-next"], True)):
            a, text, asked = self.picker(args, tty=tty)
            self.assertEqual((a, text, asked), ([], "", []), args)
        # non-TTY serve arguments are exactly today's, a remembered pick notwithstanding
        self.assertEqual(cli.serve_args([] + self.picker(tty=False)[0], ram=48, download=self.fake, exists=self.published),
                         cli.serve_args([], ram=48, download=self.fake, exists=self.published))

    def test_empty_cache_no_prompt(self):
        self.assertEqual(self.picker()[0:3], ([], "", []))

    def test_remembered_path_that_is_gone_is_ignored(self):
        self.mac_cache()
        cli.remember(str(cli.models_dir() / "Gone-7B.gguf"))
        self.assertIsNone(cli.last_choice())
        cli.last_choice_file().write_text("not json")
        self.assertIsNone(cli.last_choice())
        _, _, asked = self.picker()
        self.assertEqual(asked, ["choose a model [2]: "])

    def test_running_server_means_no_prompt(self):
        self.mac_cache()
        orig = cli.choose_model, cli.ensure_server, cli.start_background
        prompted = []
        cli.choose_model = lambda *a, **k: prompted.append(a) or []
        cli.ensure_server = lambda port, start: orig[1](port, start, is_up=lambda p: True, out=io.StringIO())
        cli.start_background = lambda *a, **k: self.fail("started a server")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["serve"]), 0)
        finally:
            cli.choose_model, cli.ensure_server, cli.start_background = orig
        self.assertEqual(prompted, [])

    def test_serve_passes_the_pick_to_the_background_server(self):
        seen = []
        orig = cli.choose_model, cli.ensure_server, cli.start_background
        cli.choose_model = lambda args, mac: ["--model", "/m.gguf"]
        cli.ensure_server = lambda port, start: start(port) or True
        cli.start_background = lambda p, mac, native, args=(): seen.append(list(args))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main(["serve", "--context", "8192"])
        finally:
            cli.choose_model, cli.ensure_server, cli.start_background = orig
        self.assertEqual(seen, [["--context", "8192", "--model", "/m.gguf"]])

    def test_models_command_lists_without_a_terminal(self):
        self.mac_cache()
        buf = io.StringIO()
        self.assertEqual(cli.list_models(True, out=buf, default=cli.TQ_L_QSA), 0)
        text = buf.getvalue()
        for n in ("Muse-Glimmer-1.5-30B-MLX-q4", "Qwen3.8-27B-TQ_L-QSA.gguf", "Qwen4-35B-A3B-MLX-mxfp4", "the default"):
            self.assertIn(n, text)
        self.assertNotIn("DFlash2  ", text)

    def test_linux_picked_model_from_the_cache_in_docker(self):
        d = cli.models_dir(); (d / "drafters").mkdir(parents=True); (d / "mtp-vocab").mkdir()
        for f in (cli.TQ_S, cli.TQ_DRAFTER, cli.TQ_VOCAB, "Other-7B.gguf"):
            (d / f).write_bytes(b"x")
        a, _, _ = self.picker(answers=("2",), mac=False)  # 1) Other-7B, 2) TQ_S, 3) default
        self.assertEqual(a, ["--model", str(d / cli.TQ_S), "-md", str(d / cli.TQ_DRAFTER), "--draft-vocab", str(d / cli.TQ_VOCAB)])
        c = cli.linux_command(a, vram=16, download=self.fake)
        self.assertEqual(self.asked, [])
        self.assertEqual(c[c.index("--model") + 1], "/models/" + cli.TQ_S)
        self.assertEqual(c[c.index("-md") + 1], "/models/" + cli.TQ_DRAFTER)
        # the Linux default file picked: linux_plan's own arguments, unchanged
        (d / cli.MUSE_XS).write_bytes(b"x")
        default = cli.linux_plan(16)[1][1]
        names = [e["name"] for e in cli.cached_models()]
        pick = str(names.index(default) + 1)
        self.assertEqual(cli.choose_model([], False, ask=lambda p: pick, out=io.StringIO(), tty=True, default=default), [])

    # Linux / NVIDIA (11-06): the model by the card's memory, Flash-Next on request, Docker or a native server
    def test_linux_24gb_gets_muse_and_its_drafter(self):
        c = cli.linux_command([], vram=24, download=self.fake)
        self.assertEqual(self.asked, [(cli.MUSE_X_REPO, cli.MUSE_M), (cli.MUSE_REPO, cli.MUSE_DRAFTER)])
        self.assertEqual(c[:2], ["docker", "run"])
        self.assertIn(cli.IMAGE, c)
        self.assertEqual(c[c.index("--model") + 1], "/models/" + cli.MUSE_M)
        self.assertEqual(c[c.index("-md") + 1], "/models/" + cli.MUSE_DRAFTER)
        self.assertNotIn("--draft-vocab", c)
        self.assertEqual(c[c.index("--context") + 1], "65536")

    def test_linux_16gb_gets_the_small_muse(self):
        c = cli.linux_command([], vram=16, download=self.fake)
        self.assertEqual(self.asked, [(cli.MUSE_REPO, cli.MUSE_XS), (cli.MUSE_REPO, cli.MUSE_DRAFTER)])
        self.assertEqual(c[c.index("--model") + 1], "/models/" + cli.MUSE_XS)
        self.assertEqual(c[c.index("-md") + 1], "/models/" + cli.MUSE_DRAFTER)
        self.assertNotIn("--draft-vocab", c)

    def test_linux_the_large_muse_starts_at_20gb(self):
        for vram, model in ((19, cli.MUSE_XS), (20, cli.MUSE_M)):
            self.assertEqual(cli.linux_plan(vram)[1], ["--model", model, "-md", cli.MUSE_DRAFTER], vram)

    def test_linux_flash_next_downloads_its_files_and_serves_the_manifest(self):
        c = cli.linux_command(["--flash-next"], vram=24, download=self.fake)
        self.assertEqual([f for _, f in self.asked], cli.FN_FILES)
        self.assertEqual(c[c.index("--model") + 1], "/models/flashnext-tqllm.tqfn")
        self.assertEqual(c[c.index("--tokenizer") + 1], "/models/flashnext-tokenizer.gguf")
        self.assertNotIn("--flash-next", c)
        self.assertEqual(c[c.index("--context") + 1], "32768")

    def test_linux_native_uses_absolute_paths(self):
        c = cli.linux_command(["--port", "9000"], vram=24, native="/opt/tqserve", download=self.fake)
        self.assertEqual(c[0], "/opt/tqserve")
        self.assertTrue(c[c.index("--model") + 1].startswith(str(cli.models_dir())))
        self.assertEqual(c[c.index("--port") + 1], "9000")

    def test_linux_pip_install_serves_the_packaged_tqserve(self):  # pip install tqllm on Linux: no Docker needed
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "tqserve"; exe.write_text("")
            orig = cli.server, cli.sys.platform, cli.linux_command, cli.check_driver
            cli.server, cli.sys.platform = (lambda: exe), "linux"
            cli.linux_command = lambda args, native=None: [native] + list(args)
            cli.check_driver = lambda: None
            try:
                self.assertEqual(cli.server_command(["--port", "9001"], False), [str(exe), "--port", "9001"])
                self.assertEqual(cli.server_command([], False, native="/opt/tqserve"), ["/opt/tqserve"])  # --native wins
            finally:
                cli.server, cli.sys.platform, cli.linux_command, cli.check_driver = orig

    def test_linux_own_model_downloads_nothing(self):
        c = cli.linux_command(["--model", "/models/x.gguf"], vram=24, download=self.fake)
        self.assertEqual(self.asked, [])
        self.assertEqual(c.count("--model"), 1)

    def test_linux_model_flag_ignores_a_broken_settings_file(self):
        # --model wins: settings.yaml is not read at all, so a file it names that is gone cannot stop the start
        (cli.models_dir()).mkdir(parents=True, exist_ok=True)
        settings.path().write_text("model: /does/not/exist.gguf\n")
        c = cli.linux_command(["--model", "/models/x.gguf"], vram=24, download=self.fake)
        self.assertEqual(self.asked, [])
        self.assertEqual(c[c.index("--model") + 1], "/models/x.gguf")

    def test_opencode_gets_a_generated_config_and_the_tqllm_model(self):
        e = cli.agent_env("opencode", 8099, env={})
        cfg = json.loads(Path(e["OPENCODE_CONFIG"]).read_text())
        self.assertEqual(cfg["provider"]["tqllm"]["options"]["baseURL"], "http://127.0.0.1:8099/v1")
        self.assertEqual(cli.agent_args("opencode", ["run", "hi"]), ["-m", cli.OPENCODE_MODEL, "run", "hi"])
        # the picked model's served id names OpenCode's model and its provider entry (#298)
        self.assertEqual(cli.agent_args("opencode", ["run"], "Qwen4-35B-A3B-MLX-mxfp4"),
                         ["-m", "tqllm/Qwen4-35B-A3B-MLX-mxfp4", "run"])
        cfg = cli.opencode_config(8086, "Qwen4-35B-A3B-MLX-mxfp4")
        self.assertEqual(list(cfg["provider"]["tqllm"]["models"]), ["Qwen4-35B-A3B-MLX-mxfp4"])
        self.assertEqual(list(cli.opencode_config(8086)["provider"]["tqllm"]["models"]), ["qwen3.8-27b"])
        self.assertEqual(cli.agent_args("opencode", ["-m", "x/y"]), ["-m", "x/y"])

    def test_background_start_passes_the_options(self):
        seen = []
        orig = cli.server_command, cli.subprocess.Popen
        cli.server_command = lambda rest, mac, native: seen.append(list(rest)) or ["true"]
        cli.subprocess.Popen = lambda *a, **k: type("P", (), {"pid": 1})()
        try:
            cli.start_background(9001, True, None, ["--qsa", "--context", "131072"])
        finally:
            cli.server_command, cli.subprocess.Popen = orig
        self.assertEqual(seen, [["--qsa", "--context", "131072", "--port", "9001"]])

    def test_running_server_is_reused(self):
        started = []
        self.assertFalse(cli.ensure_server(8086, started.append, is_up=lambda p: True, out=io.StringIO()))
        self.assertEqual(started, [])

    def test_missing_server_is_started_and_awaited(self):
        state = {"calls": 0}
        def up(p):
            state["calls"] += 1
            return state["calls"] > 2
        started = []
        self.assertTrue(cli.ensure_server(8090, lambda p: started.append(p), is_up=up, poll=0.0, out=io.StringIO()))
        self.assertEqual(started, [8090])

    def test_server_that_exits_is_reported(self):
        class Dead:
            returncode = 3
            def poll(self): return 3
        with self.assertRaises(SystemExit):
            cli.ensure_server(8091, lambda p: Dead(), is_up=lambda p: False, poll=0.0, out=io.StringIO())

    def test_stop_without_a_started_server(self):
        self.assertEqual(cli.stop_server(), 1)

    def test_second_start_waits_for_the_loading_server(self):
        """Two `tqllm` while the model loads: the second start's pid replaced the first one's, so stop missed the server."""
        p = self.spawn("import time\nprint('up', flush=True)\ntime.sleep(60)")
        polls, started = [], []

        def up(port):
            polls.append(port)
            return len(polls) > 2
        self.assertFalse(cli.ensure_server(8086, lambda port: started.append(port), is_up=up, poll=0.0, out=io.StringIO()))
        self.assertEqual(started, [])
        self.assertEqual((Path(self.tmp.name) / "server.pid").read_text(), str(p.pid))

    def test_loading_server_that_dies_is_reported(self):
        alive = [7, 7, None]
        with self.assertRaises(SystemExit):
            cli.ensure_server(8086, lambda p: self.fail("started a server"), is_up=lambda p: False, poll=0.0,
                              out=io.StringIO(), recorded=lambda p: alive.pop(0))

    def test_stale_record_of_another_program_is_ignored(self):
        cli.pid_file(8086).write_text(str(os.getpid()))
        self.assertIsNone(cli.recorded_server(8086, command=lambda pid: "/usr/bin/vim notes.txt"))
        self.assertEqual(cli.recorded_server(8086, command=lambda pid: "/x/tqserve --port 8086"), os.getpid())

    def test_each_port_keeps_its_own_record(self):
        self.assertNotEqual(cli.pid_file(8086), cli.pid_file(9001))

    def spawn(self, body):
        p = subprocess.Popen([sys.executable, "-c", body, "tqserve"], start_new_session=True, stdout=subprocess.PIPE)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        p.stdout.readline()  # the signal handler is set
        threading.Thread(target=p.wait, daemon=True).start()  # reap it: a zombie still has a pid
        (Path(self.tmp.name) / "server.pid").write_text(str(p.pid))
        return p

    def test_stop_returns_once_the_server_is_gone(self):
        p = self.spawn("import signal,sys,time\nsignal.signal(signal.SIGTERM, lambda *a: (time.sleep(1), sys.exit(0)))\n"
                       "print('up', flush=True)\ntime.sleep(60)")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.stop_server(), 0)
        self.assertEqual(cli.process_command(p.pid), "")
        self.assertFalse(cli.pid_file(8086).exists())

    def test_stop_keeps_the_record_of_a_server_that_stays(self):
        p = self.spawn("import signal,time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nprint('up', flush=True)\ntime.sleep(60)")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.stop_server(wait=0.5), 1)
        self.assertIn("still stopping", out.getvalue())
        self.assertIn(f"kill -9 -- -{p.pid}", out.getvalue())
        self.assertTrue(cli.pid_file(8086).exists())

    def test_stop_names_a_server_it_did_not_start(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.stop_server(is_up=lambda p: True), 1)
        self.assertIn("no record", out.getvalue())

    def test_tq_l_qsa_preferred_once_published(self):
        cli.serve_args([], ram=48, download=self.fake, exists=lambda r, f: True)
        self.assertEqual(self.asked[0], (cli.TQ_REPO, cli.TQ_L_QSA))

    def test_mac_own_drafter_is_the_only_one(self):
        for args in (["-md", "/mine.gguf"], ["--model-draft", "/mine.gguf"],
                    ["--model", "/m/Qwen3.8-27B-X.gguf", "-md", "/mine.gguf"]):
            got = []
            a = cli.serve_args(list(args), ram=48, download=got.extend, exists=lambda r, f: True)
            self.assertEqual(sum(x in ("-md", "--model-draft") for x in a), 1, args)
            self.assertIn("/mine.gguf", a, args)
            self.assertNotIn(cli.DRAFTER, [f for _, f in got], args)

    def test_mac_model_option_does_not_read_a_broken_settings_file(self):
        settings.path().write_text("model: [\n")
        a = cli.serve_args(["--model", "/x.gguf"], ram=48, download=lambda f: None, exists=lambda r, f: True)
        self.assertEqual(a[a.index("--context") + 1], "65536")

    def test_downloaded_file_wins_without_network(self):
        d = cli.models_dir(); d.mkdir(parents=True, exist_ok=True); (d / cli.TQ_L).write_bytes(b"x")
        self.assertEqual(cli.pick(cli.model_candidates(ram=48), exists=lambda r, f: False), (cli.TQ_REPO, cli.TQ_L))

    def test_nothing_reachable_is_reported(self):
        with self.assertRaises(SystemExit):
            cli.pick(cli.model_candidates(ram=48), exists=lambda r, f: False)

    def test_hub_model_with_file(self):
        a = cli.serve_args(["--model", "someone/Some-27B-GGUF/some-Q4.gguf"], ram=48, download=self.fake, exists=self.published)
        self.assertIn(("someone/Some-27B-GGUF", "some-Q4.gguf"), self.asked)
        self.assertTrue(a[a.index("--model") + 1].endswith("some-Q4.gguf"))

    def test_hub_repo_with_one_model_file(self):
        p = cli.hub_model("someone/Repo", self.fake, list_files=lambda r: ["README.md", "m.gguf", "m-draft.gguf"])
        self.assertTrue(p.endswith("m.gguf"))
        with self.assertRaises(SystemExit):
            cli.hub_model("someone/Repo", self.fake, list_files=lambda r: ["a.gguf", "b.gguf"])

    def test_hub_model_refuses_a_file_outside_the_folder(self):
        for value in ["someone/Repo/../../x", "someone/Repo/a//b", "someone/Repo/..", "someone/Repo/C:x"]:
            with self.subTest(value=value):
                with self.assertRaises(SystemExit) as cm:
                    cli.hub_model(value, self.fake)
                self.assertEqual(str(cm.exception), f"tqllm: {value.split('/', 2)[2]} is not a file name inside a repository.")
        self.assertEqual(self.asked, [])

    def test_linux_hub_model_with_file_docker_and_native(self):
        c = cli.linux_command(["--model", "someone/Some-27B-GGUF/some-Q4.gguf"], vram=24, download=self.fake)
        self.assertEqual(self.asked, [("someone/Some-27B-GGUF", "some-Q4.gguf")])
        self.assertEqual(c[c.index("--model") + 1], "/models/some-Q4.gguf")

        self.asked.clear()
        c_nat = cli.linux_command(["-m", "someone/Some-27B-GGUF/some-Q4.gguf"], vram=24, native="/opt/tqserve", download=self.fake)
        self.assertEqual(self.asked, [("someone/Some-27B-GGUF", "some-Q4.gguf")])
        self.assertEqual(c_nat[c_nat.index("-m") + 1], str(cli.models_dir() / "some-Q4.gguf"))

        self.asked.clear()
        c_eq = cli.linux_command(["--model=someone/Some-27B-GGUF/some-Q4.gguf"], vram=24, download=self.fake)
        self.assertEqual(self.asked, [("someone/Some-27B-GGUF", "some-Q4.gguf")])
        self.assertIn("--model=/models/some-Q4.gguf", c_eq)

        self.asked.clear()
        local_f = cli.models_dir() / "local-Q4.gguf"
        local_f.parent.mkdir(parents=True, exist_ok=True)
        local_f.write_bytes(b"x")
        c_local_eq = cli.linux_command([f"--model={local_f}"], vram=24, download=self.fake)
        self.assertEqual(self.asked, [])
        self.assertIn("--model=/models/local-Q4.gguf", c_local_eq)

    def test_linux_hub_repo_single_file_and_traversal_refused(self):
        c = cli.linux_command(
            ["--model", "someone/Repo"],
            vram=24,
            native="/opt/tqserve",
            download=self.fake,
            list_files=lambda r: ["README.md", "m.gguf", "m-draft.gguf"],
        )
        self.assertEqual(self.asked, [("someone/Repo", "m.gguf")])
        self.assertEqual(c[c.index("--model") + 1], str(cli.models_dir() / "m.gguf"))

        self.asked.clear()
        with self.assertRaises(SystemExit):
            cli.linux_command(["--model", "someone/Repo/../../x"], vram=24, download=self.fake)
        self.assertEqual(self.asked, [])

    def test_linux_model_subfolder_in_models_dir_and_missing_gguf_and_empty_repo(self):
        # 1. Existing file in a subfolder of models_dir() must be used locally without asking Hugging Face.
        sub = cli.models_dir() / "sub"
        sub.mkdir(parents=True, exist_ok=True)
        local_sub = sub / "a.gguf"
        local_sub.write_bytes(b"x")
        c_docker = cli.linux_command(
            ["--model", "sub/a.gguf"],
            vram=24,
            download=self.fake,
            list_files=lambda r: self.fail(f"should not query Hugging Face for {r}"),
        )
        self.assertEqual(self.asked, [])
        self.assertEqual(c_docker[c_docker.index("--model") + 1], "/models/sub/a.gguf")

        c_nat = cli.linux_command(
            ["--model", "sub/a.gguf"],
            vram=24,
            native="/opt/tqserve",
            download=self.fake,
            list_files=lambda r: self.fail(f"should not query Hugging Face for {r}"),
        )
        self.assertEqual(self.asked, [])
        self.assertEqual(c_nat[c_nat.index("--model") + 1], str(local_sub))

        # 2. Mistyped one-slash local .gguf path reports missing file instead of querying Hugging Face.
        with self.assertRaises(SystemExit) as cm_miss:
            cli.linux_command(
                ["--model", "sub/missing.gguf"],
                vram=24,
                download=self.fake,
                list_files=lambda r: self.fail(f"should not query Hugging Face for {r}"),
            )
        self.assertIn("not found", str(cm_miss.exception).lower())
        self.assertIn("sub/missing.gguf", str(cm_miss.exception))
        self.assertEqual(self.asked, [])

        # 3. Hugging Face repo with no GGUF (e.g. EXL3 / FITQ folder) explains it has no GGUF and how to pass a local folder.
        with self.assertRaises(SystemExit) as cm_empty:
            cli.hub_model("someone/Some-FITQ", self.fake, list_files=lambda r: ["config.json", "model.safetensors"])
        msg = str(cm_empty.exception).lower()
        self.assertIn("no gguf", msg)
        self.assertIn("download", msg)
        self.assertIn("path", msg)
        self.assertNotIn("0 model files", msg)

    # Linux driver checks and tqllm doctor (1.9.0)
    def test_driver_missing_says_how_to_install(self):
        m = cli.driver_problem("", True)
        self.assertIn("no NVIDIA driver", m)
        self.assertIn("580", m)

    def test_driver_too_old(self):
        m = cli.driver_problem("550.120, NVIDIA GeForce RTX 3090, 24576\n", True)
        self.assertIn("550.120 is older than 580", m)

    def test_driver_ok_but_libcuda_missing(self):
        self.assertIn("libcuda.so.1", cli.driver_problem("580.95.05, NVIDIA GeForce RTX 3090, 24576", False))

    def test_driver_ok(self):
        self.assertIsNone(cli.driver_problem("590.44.01, NVIDIA GB10, [N/A]\n", True))

    def test_serve_refuses_before_starting_without_a_driver(self):
        orig = cli.sys.platform
        cli.sys.platform = "linux"
        try:
            with self.assertRaises(SystemExit) as e:
                cli.check_driver(query=lambda: "", libcuda=lambda: False)
            self.assertIn("no NVIDIA driver", str(e.exception))
            cli.check_driver(query=lambda: "580.95.05, RTX 3090, 24576", libcuda=lambda: True)  # no exit
        finally:
            cli.sys.platform = orig

    def _doctor(self, smi, libcuda, libs, version_rc=0):
        import io
        d = Path(self.tmp.name)
        exe = d / "tqserve"; exe.write_text("")
        lib = d / "lib"; lib.mkdir(exist_ok=True)
        for f in (cli.CUDA_LIBS if libs else ()):
            (lib / f).write_text("")
        ran = []

        class R:
            returncode, stdout, stderr = version_rc, "tqserve 0123abcd\n", "boom\n"

        out = io.StringIO()
        orig = cli.sys.platform
        cli.sys.platform = "linux"
        try:
            rc = cli.doctor(query=lambda: smi, libcuda=lambda: libcuda, exe=exe, lib_dir=lib, models=d / "models",
                            run=lambda *a, **k: ran.append(a) or R(), out=out)
        finally:
            cli.sys.platform = orig
        return rc, out.getvalue(), ran

    def test_doctor_ready(self):
        rc, text, ran = self._doctor("580.95.05, NVIDIA GeForce RTX 3090, 24576", True, True)
        self.assertEqual(rc, 0, text)
        self.assertIn("tqserve 0123abcd", text)
        self.assertIn("ready", text)

    def test_doctor_without_driver_fails_and_does_not_start_tqserve(self):
        rc, text, ran = self._doctor("", False, True)
        self.assertEqual(rc, 1)
        self.assertIn("no NVIDIA driver", text)
        self.assertEqual(ran, [])

    def test_doctor_names_missing_pip_cuda_libs(self):
        rc, text, _ = self._doctor("580.95.05, RTX 3090, 24576", True, False)
        self.assertEqual(rc, 1)
        self.assertIn("libcublas.so.13", text)

    def test_doctor_reports_tqserve_failure(self):
        rc, text, _ = self._doctor("580.95.05, RTX 3090, 24576", True, True, version_rc=2)
        self.assertEqual(rc, 1)
        self.assertIn("exit 2", text)

    def test_docker_fallback_uses_this_release(self):
        self.assertEqual(cli.IMAGE, "ghcr.io/turbo-tan/tqllm:" + cli.image_tag(cli.package_version()))
        self.assertNotIn("1.6.0", cli.IMAGE)
        self.assertEqual(cli.image_tag("1.9.0.post1"), "1.9.0")
        self.assertEqual(cli.image_tag("1.9.0"), "1.9.0")

    def test_tqserve_command_checks_the_driver_before_exec(self):
        d = Path(self.tmp.name); exe = d / "tqserve"; exe.write_text("")
        orig = cli.server, cli.sys.platform, cli.gpu_query, cli.os.execv
        execs = []
        cli.server, cli.sys.platform, cli.gpu_query = (lambda: exe), "linux", (lambda: "")
        cli.os.execv = lambda *a: execs.append(a)
        try:
            with self.assertRaises(SystemExit) as e:
                cli.tqserve_main()
            self.assertIn("no NVIDIA driver", str(e.exception))
            self.assertEqual(execs, [])
            cli.server = lambda: d / "missing"
            with self.assertRaises(SystemExit) as e:
                cli.tqserve_main()
            self.assertIn("missing from the package", str(e.exception))
        finally:
            cli.server, cli.sys.platform, cli.gpu_query, cli.os.execv = orig

    def test_version_flag(self):
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli.main(["--version"]), 0)
        self.assertIn(cli.package_version(), buf.getvalue())


class CliSettings(unittest.TestCase):
    """settings.yaml: the model, drafter and context it names reach the serve command."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=REAL_TMP)
        self.saved = os.environ.get("TQLLM_HOME")
        os.environ["TQLLM_HOME"] = self.tmp.name
        self.asked = []

    def tearDown(self):
        if self.saved is None:
            os.environ.pop("TQLLM_HOME", None)
        else:
            os.environ["TQLLM_HOME"] = self.saved
        self.tmp.cleanup()

    def fake(self, files):
        self.asked += files

    def write_settings(self, text):
        (Path(self.tmp.name) / "settings.yaml").write_text(text)

    def test_linux_model_and_drafter_from_settings(self):
        self.write_settings("model: YTan2000/Qwen3.8-27B-TQ3_4S/Qwen3.8-27B-TQ3_4S.gguf\n"
                            "drafter: YTan2000/Qwen3.8-27B-TQ/drafters/Qwen3.8-27B-DFlash2-TQ3.gguf\n")
        c = cli.linux_command([], vram=24, download=self.fake)
        self.assertEqual(self.asked, [("YTan2000/Qwen3.8-27B-TQ3_4S", "Qwen3.8-27B-TQ3_4S.gguf"),
                                      ("YTan2000/Qwen3.8-27B-TQ", "drafters/Qwen3.8-27B-DFlash2-TQ3.gguf")])
        self.assertEqual(c[c.index("--model") + 1], "/models/Qwen3.8-27B-TQ3_4S.gguf")
        self.assertEqual(c[c.index("-md") + 1], "/models/drafters/Qwen3.8-27B-DFlash2-TQ3.gguf")

    def test_linux_model_alone_has_no_drafter(self):
        self.write_settings("model: YTan2000/Qwen3.8-27B-TQ3_4S/Qwen3.8-27B-TQ3_4S.gguf\n")
        c = cli.linux_command([], vram=24, download=self.fake)
        self.assertNotIn("-md", c)
        self.assertEqual(self.asked, [("YTan2000/Qwen3.8-27B-TQ3_4S", "Qwen3.8-27B-TQ3_4S.gguf")])

    def test_linux_own_file_with_native(self):
        f = Path(self.tmp.name) / "models" / "Qwen3.8-27B-TQ3_4S" / "Qwen3.8-27B-TQ3_4S.gguf"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x")
        self.write_settings(f"model: {f}\n")
        c = cli.linux_command([], vram=24, native="/opt/tqserve", download=self.fake)
        self.assertEqual(c[0], "/opt/tqserve")
        self.assertEqual(c[c.index("--model") + 1], str(f))

    def test_docker_inside_models_folder(self):
        f = Path(self.tmp.name) / "models" / "Qwen3.8-27B-TQ3_4S" / "Qwen3.8-27B-TQ3_4S.gguf"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x")
        self.write_settings(f"model: {f}\n")
        c = cli.linux_command([], vram=24, download=self.fake)
        self.assertEqual(c[c.index("--model") + 1], "/models/Qwen3.8-27B-TQ3_4S/Qwen3.8-27B-TQ3_4S.gguf")

    def test_docker_models_folder_is_a_symbolic_link(self):
        # the models folder points at another folder: the resolved path is what Docker mounts, so the file is inside it
        real = Path(self.tmp.name) / "elsewhere" / "models"
        (real / "drafters").mkdir(parents=True)
        f = real / "Qwen3.8-27B-TQ3_4S.gguf"
        f.write_bytes(b"x")
        d = cli.models_dir()
        d.parent.mkdir(parents=True, exist_ok=True)
        d.symlink_to(real, target_is_directory=True)
        self.write_settings(f"model: {f}\n")
        c = cli.linux_command([], vram=24, download=self.fake)
        self.assertEqual(c[c.index("--model") + 1], "/models/Qwen3.8-27B-TQ3_4S.gguf")
        self.assertIn(f"{d}:/models:ro", c)

    def test_docker_outside_models_folder(self):
        f = Path(self.tmp.name) / "Qwen3.8-27B-TQ3_4S.gguf"
        f.write_bytes(b"x")
        self.write_settings(f"model: {f}\n")
        with self.assertRaises(SystemExit) as ctx:
            cli.linux_command([], vram=24, download=self.fake)
        self.assertIn("Docker sees only the files in", str(ctx.exception))
        self.assertIn(f"move {f} there", str(ctx.exception))

    def test_mac_model_and_drafter_from_settings(self):
        self.write_settings("model: YTan2000/Qwen3.8-27B-TQ3_4S/Qwen3.8-27B-TQ3_4S.gguf\n"
                            "drafter: YTan2000/Qwen3.8-27B-TQ/drafters/Qwen3.8-27B-DFlash2-TQ3.gguf\n")
        a = cli.serve_args([], ram=48, download=self.fake, exists=lambda r, f: True)
        self.assertEqual(self.asked, [("YTan2000/Qwen3.8-27B-TQ3_4S", "Qwen3.8-27B-TQ3_4S.gguf"),
                                      ("YTan2000/Qwen3.8-27B-TQ", "drafters/Qwen3.8-27B-DFlash2-TQ3.gguf")])
        self.assertEqual(a[a.index("--model") + 1], str(cli.models_dir() / "Qwen3.8-27B-TQ3_4S.gguf"))
        self.assertEqual(a[a.index("-md") + 1], str(cli.models_dir() / "drafters/Qwen3.8-27B-DFlash2-TQ3.gguf"))

    def test_model_flag_wins_over_settings(self):
        self.write_settings("model: YTan2000/Qwen3.8-27B-TQ3_4S/Qwen3.8-27B-TQ3_4S.gguf\n")
        a = cli.serve_args(["--model", "/my-model.gguf"], ram=48, download=self.fake, exists=lambda r, f: True)
        self.assertEqual(a[a.index("--model") + 1], "/my-model.gguf")
        self.assertEqual(self.asked, [])

    def test_context_from_settings(self):
        self.write_settings("context: 32768\n")
        a = cli.serve_args([], ram=48, download=self.fake, exists=lambda r, f: True)
        self.assertEqual(a[a.index("--context") + 1], "32768")
        c = cli.linux_command([], vram=24, download=self.fake)
        self.assertEqual(c[c.index("--context") + 1], "32768")

    def test_settings_command_prints_path_and_model(self):
        self.write_settings("model: YTan2000/Qwen3.8-27B-TQ3_4S/Qwen3.8-27B-TQ3_4S.gguf\n")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli.main(["settings"]), 0)
        text = buf.getvalue()
        self.assertIn("settings.yaml", text)
        self.assertIn("default model: Qwen3.8-27B-TQ3_4S.gguf", text)
        self.assertIn("(from settings.yaml)", text)

    def test_without_settings_file_everything_is_as_today(self):
        a = cli.serve_args([], ram=48, download=self.fake, exists=lambda r, f: True)
        self.assertEqual(self.asked, [(cli.TQ_REPO, cli.TQ_L_QSA), (cli.MLX_REPO, cli.DRAFTER)])
        self.assertEqual(a[a.index("--context") + 1], "65536")
        c = cli.linux_command([], vram=24, download=self.fake)
        self.assertEqual(c[c.index("--context") + 1], "65536")
        self.assertIn("-md", c)


if __name__ == "__main__":
    unittest.main()
