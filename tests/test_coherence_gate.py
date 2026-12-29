"""tools/coherence_gate.py: load-failure diagnosis plus real-usage checks (thinking, sampling, tools, deep needles)."""
import importlib.util
import os
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("coherence_gate", REPO / "tools/coherence_gate.py")
cg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cg)
FAKE = str(REPO / "tools/tests_coherence/fake_tqserve.py")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def fake_server(d, body):
    p = Path(d) / "fake_tqserve"
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


class LoadExitReason(unittest.TestCase):
    def run_fake(self, body):
        with tempfile.TemporaryDirectory() as d:
            return cg.run_row(fake_server(d, body), "fake", "-", "--model x.gguf", free_port(), d)

    def test_signal_and_last_line(self):
        res = self.run_fake('echo "deepseek41: pinned host expert tier 108/108 chunks"; kill -SEGV $$')
        self.assertIn("server exited during load", res["error"])
        self.assertIn("signal SIGSEGV", res["error"])
        self.assertIn("pinned host expert tier 108/108", res["error"])

    def test_exit_code(self):
        res = self.run_fake('echo "loading"; echo "fatal: out of pinned memory" >&2; exit 3')
        self.assertIn("rc=3", res["error"])
        self.assertIn("fatal: out of pinned memory", res["error"])

    def test_death_during_concurrent_requests(self):
        """The sequential questions pass, then the server is killed while the four parallel ones are in flight."""
        body = r'''exec python3 - "$@" <<'PY'
import http.server, json, os, signal, sys, threading
n, lock = 0, threading.Lock()
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self): self.send_response(200); self.end_headers()
    def do_POST(self):
        global n
        q = self.rfile.read(int(self.headers["Content-Length"])).decode()
        with lock: n += 1; k = n
        if k > SEQ: print("last words", flush=True); os.kill(os.getpid(), signal.SIGKILL)
        a = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(a))); self.end_headers(); self.wfile.write(a)
port = int(sys.argv[sys.argv.index("--port") + 1])
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
PY'''.replace("SEQ", str(len(cg.QS)))
        res = self.run_fake(body)
        self.assertIn("died during the concurrent requests", res.get("error", ""))
        self.assertIn("signal SIGKILL", res["error"])
        self.assertIn("last words", res["error"])

    def test_home_expanded_in_every_token(self):
        self.assertEqual(cg.expand_args("--model ~/m.gguf -md ~/d.gguf"),
                         ["--model", os.path.expanduser("~/m.gguf"), "-md", os.path.expanduser("~/d.gguf")])


class RealUsageChecks(unittest.TestCase):
    def run_mode(self, mode, checks, args="--model x.gguf --context 32768 --qsa-from 16384", require_reasoning=False):
        with tempfile.TemporaryDirectory() as d:
            r = cg.run_row(FAKE, "m", f"FAKE_MODE={mode}", args, free_port(), d,
                           checks=checks, require_reasoning=require_reasoning)
            r["pass"] = cg.row_passed(r, checks)
            return r

    def test_full_suite_passes(self):
        r = self.run_mode("good", cg.EXTRA_CHECKS, require_reasoning=True)
        self.assertTrue(r["pass"], r)
        for k in ("thinking", "sampling_quality", "sampling_seed", "tools_call", "tools_followup",
                  "deep_start", "deep_mid", "deep_end"):
            self.assertTrue(r["checks"][k]["ok"], (k, r["checks"].get(k)))

    def test_real_usage_failure_modes(self):
        cases = [
            ("bad_thinking", ("thinking",), "thinking", False),
            ("loop_reasoning", ("thinking",), "thinking", False),
            ("empty_reasoning", ("thinking",), "thinking", True),
            ("garbage_reasoning", ("thinking",), "thinking", True),
            ("nondet_sampling", ("sampling",), "sampling_seed", False),
            ("ignore_seed", ("sampling",), "sampling_quality", False),
            ("garbage_sampling", ("sampling",), "sampling_quality", False),
            ("bad_tool_name", ("tools",), "tools_call", False),
            ("bad_tool_json", ("tools",), "tools_call", False),
            ("bad_tool_followup", ("tools",), "tools_followup", False),
            ("wrong_deep_mid", ("deep",), "deep_mid", False),
        ]
        for mode, checks, bad_key, req_reason in cases:
            with self.subTest(mode=mode):
                r = self.run_mode(mode, checks, require_reasoning=req_reason)
                self.assertFalse(r["pass"], r)
                self.assertFalse(r["checks"][bad_key]["ok"], r)

    def test_terse_arithmetic_reasoning_passes(self):
        r = self.run_mode("terse_reasoning", ("thinking",), require_reasoning=True)
        self.assertTrue(r["pass"], r)
        self.assertTrue(r["checks"]["thinking"]["ok"], r)

    def test_sampling_sends_cache_prompt_false_and_skips_seed_only(self):
        r_cp = self.run_mode("assert_cache_prompt_false", ("sampling",))
        self.assertTrue(r_cp["pass"], r_cp)
        no_seed = cg.parse_checks_spec("full,-sampling_seed", ())
        self.assertIn("-sampling_seed", no_seed)
        r_skip = self.run_mode("nondet_sampling", no_seed)
        self.assertTrue(r_skip["pass"], r_skip)
        self.assertIn("sampling_quality", r_skip["checks"])
        self.assertNotIn("sampling_seed", r_skip["checks"])
        # Skipping sampling_seed must still fail when seed 43 == seed 42 (temperature/seed ignored).
        r_ign = self.run_mode("ignore_seed", no_seed)
        self.assertFalse(r_ign["pass"], r_ign)
        self.assertFalse(r_ign["checks"]["sampling_quality"]["ok"], r_ign)

    def test_cli_suite_full_and_matrix_column(self):
        with tempfile.TemporaryDirectory() as d:
            m = Path(d) / "matrix.txt"
            m.write_text("ok_full | FAKE_MODE=good | --model a.gguf --context 32768 | full\n"
                         "ok_noseed | FAKE_MODE=nondet_sampling | --model c.gguf --context 32768 | -sampling_seed\n"
                         "bad_think | FAKE_MODE=bad_thinking | --model b.gguf | thinking\n")
            out = Path(d) / "out"
            p = subprocess.run([sys.executable, str(REPO / "tools/coherence_gate.py"), FAKE, str(m),
                                "--out", str(out), "--port", str(free_port())],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
            self.assertIn("PASS ok_full", p.stdout)
            self.assertIn("PASS ok_noseed", p.stdout)
            self.assertIn("FAIL bad_think", p.stdout)
            p2 = subprocess.run([sys.executable, str(REPO / "tools/coherence_gate.py"), FAKE, str(m),
                                 "--only", "ok_noseed", "--suite", "full", "--out", str(out),
                                 "--port", str(free_port())],
                                capture_output=True, text=True, timeout=120)
            self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
            self.assertIn("coherence gate: PASS (1/1 rows)", p2.stdout)


class SlotContextBudget(unittest.TestCase):
    def test_deep_target_clamps_to_slot_context(self):
        self.assertEqual(
            cg.compute_deep_target_tokens(["--context", "32768", "--qsa-from", "4096", "--np", "4"],
                                          {"context": 8192}, "auto"),
            6144,
        )
        t_4k = cg.compute_deep_target_tokens([], {"context": 4096}, "auto")
        self.assertEqual(t_4k, 3456)
        self.assertLess(t_4k + 128, 4096)
        self.assertGreaterEqual(t_4k, 90 * 33)
        with self.assertRaisesRegex(ValueError, "3000"):
            cg.compute_deep_target_tokens([], {"context": 3000}, "auto")
        self.assertEqual(
            cg.compute_deep_target_tokens(["--context", "32768", "--np", "4"], {}, "auto"),
            6144,
        )
        self.assertEqual(
            cg.compute_deep_target_tokens(["--context", "32768", "--np", "4", "--kv-unified"], {}, "auto"),
            24576,
        )
        self.assertEqual(cg.compute_deep_target_tokens([], {}, "auto"), 10240)
        self.assertEqual(cg.compute_deep_target_tokens(["--qsa-from", "24576"], {"context": 32768}, "auto"), 26624)
        self.assertEqual(cg.compute_deep_target_tokens(["--qsa-from", "4096"], {"context": 32768}, "auto"), 24576)
        self.assertEqual(cg.compute_deep_target_tokens([], {"context": 16384}, "auto"), 14336)
        self.assertEqual(cg.compute_deep_target_tokens([], {"context": 12288}, "auto"), 10240)
        self.assertEqual(cg.compute_deep_target_tokens([], {"context": 5000}, "auto"), 4096)

    def test_explicit_deep_tokens_exceeding_slot_raises(self):
        with self.assertRaisesRegex(ValueError, "8192"):
            cg.compute_deep_target_tokens([], {"context": 8192}, "10240")
        with self.assertRaisesRegex(ValueError, "8192"):
            cg.compute_deep_target_tokens([], {"context": 8192}, "8000")
        with self.assertRaisesRegex(ValueError, "4096"):
            cg.compute_deep_target_tokens([], {"context": 4096}, "4096")
        self.assertEqual(cg.compute_deep_target_tokens([], {"context": 4096}, "3456"), 3456)
        self.assertEqual(cg.compute_deep_target_tokens([], {"context": 4096}, "2000"), 2970)
        self.assertEqual(cg.compute_deep_target_tokens([], {"context": 8192}, "6000"), 6000)
        self.assertEqual(cg.compute_deep_target_tokens([], {}, "10240"), 10240)

    def test_slot_context_kvu_and_repeated_flags_last_wins(self):
        self.assertEqual(cg.slot_context(["--context", "32768", "--np", "4", "-kvu"], {}), 32768)
        self.assertEqual(
            cg.compute_deep_target_tokens(["--context", "32768", "--np", "4", "-kvu"], {}, "auto"),
            24576,
        )
        self.assertEqual(
            cg.slot_context(["--context", "16384", "--context", "32768", "--np", "4", "--np", "2"], {}),
            16384,
        )
        self.assertEqual(cg.parse_flag_int(["--context", "16384", "--context", "32768"], "--context"), 32768)
        self.assertEqual(cg.parse_flag_int(["--np", "4", "--np", "2"], "--np"), 2)
        self.assertEqual(cg.parse_flag_int(["--qsa-from", "24576", "--qsa-from", "off"], "--qsa-from"), 0)
        self.assertEqual(cg.parse_flag_int(["--context", "16384", "--context=32768"], "--context"), 32768)
        self.assertEqual(cg.parse_flag_int(["--np=2", "--np", "4"], "--np"), 4)
        self.assertEqual(cg.parse_flag_int(["--context", "bad", "--context", "16384"], "--context"), 16384)
        self.assertEqual(cg.parse_flag_int(["--context", "16384", "--context"], "--context"), 0)
        self.assertEqual(cg.parse_flag_int(["--context", "16384", "--context="], "--context"), 0)

    def test_run_row_8192_slot_reports_longdoc_error_and_clamps_deep(self):
        with tempfile.TemporaryDirectory() as d:
            r = cg.run_row(FAKE, "m", "FAKE_MODE=good FAKE_CONTEXT=8192",
                           "--model x.gguf --context 32768 --qsa-from 4096 --np 4",
                           free_port(), d, checks=("deep",))
            r["pass"] = cg.row_passed(r, ("deep",))
            self.assertFalse(r["pass"], r)
            self.assertFalse(r["checks"]["longdoc"]["ok"], r["checks"]["longdoc"])
            self.assertIn("slot context 8192", r["checks"]["longdoc"]["answer"])
            self.assertIn("prompt", r["checks"]["longdoc"]["answer"])
            for k in ("deep_start", "deep_mid", "deep_end"):
                self.assertTrue(r["checks"][k]["ok"], (k, r["checks"][k]))
            self.assertIn("target~6144tok", r["checks"]["deep_start"]["answer"])

    def test_run_row_oversized_explicit_deep_tokens_reports_slot_error(self):
        with tempfile.TemporaryDirectory() as d:
            r = cg.run_row(FAKE, "m", "FAKE_MODE=good FAKE_CONTEXT=8192",
                           "--model x.gguf --context 32768 --np 4",
                           free_port(), d, checks=("deep",), deep_tokens="10240")
            r["pass"] = cg.row_passed(r, ("deep",))
            self.assertFalse(r["pass"], r)
            for k in ("deep_start", "deep_mid", "deep_end"):
                self.assertFalse(r["checks"][k]["ok"], (k, r["checks"][k]))
                self.assertIn("8192", r["checks"][k]["answer"])

    def test_matrix_example_full_row_fits_slot_context(self):
        rows = cg.parse_matrix_rows(REPO / "tools/coherence_matrix.example.txt")
        self.assertTrue(rows)
        longdoc_q = next(q for qn, q, _ in cg.QS if qn == "longdoc")
        for name, _, args, _ in rows:
            slot_ctx = cg.slot_context(cg.expand_args(args), {})
            self.assertGreater(slot_ctx, 0, name)
            self.assertIsNone(cg.longdoc_context_error(longdoc_q, slot_ctx), f"{name}: {slot_ctx}")
        full_rows = [r for r in rows if "deep" in cg.parse_checks_spec(r[3], ())]
        self.assertTrue(full_rows)
        for name, _, args, _ in full_rows:
            slot_ctx = cg.slot_context(cg.expand_args(args), {})
            self.assertGreaterEqual(slot_ctx, 16384, f"{name}: slot context {slot_ctx} < 16384")


if __name__ == "__main__":
    unittest.main()
