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


if __name__ == "__main__":
    unittest.main()
