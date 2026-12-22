"""tools/coherence_gate.py: a server that dies during load reports how it died (exit code or signal) and its last log
line, so an intermittent load failure in a release gate can be diagnosed from results.json alone."""
import importlib.util
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("coherence_gate", REPO / "tools/coherence_gate.py")
cg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cg)


def fake_server(d, body):
    p = Path(d) / "fake_tqserve"
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


class LoadExitReason(unittest.TestCase):
    def run_fake(self, body):
        with tempfile.TemporaryDirectory() as d:
            return cg.run_row(fake_server(d, body), "fake", "-", "--model x.gguf", 18999, d)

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


if __name__ == "__main__":
    unittest.main()
