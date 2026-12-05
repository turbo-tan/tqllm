"""coherence_gate.py: the pass rule, the garbage test, server failures and the exit code (fake tqserve, no GPU)."""
import importlib.util, os, socket, subprocess, sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("cg", os.path.join(HERE, "..", "coherence_gate.py"))
cg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cg)
FAKE = os.path.join(HERE, "fake_tqserve.py")


def port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def row(tmp_path, mode):
    r = cg.run_row(FAKE, "m", f"FAKE_MODE={mode}", "--model x.gguf", port(), str(tmp_path))
    r["pass"] = "error" not in r and len(r["checks"]) == len(cg.QS) + len(cg.CONC) and all(c["ok"] for c in r["checks"].values())
    return r


def test_good_model_passes(tmp_path):
    r = row(tmp_path, "good")
    assert r["pass"], r


def test_garbage_fails_every_check(tmp_path):
    # the 12-05 V100 output ("sRi s?@%@@@@...") must never pass
    r = row(tmp_path, "garbage")
    assert not r["pass"] and not any(c["ok"] for c in r["checks"].values())


def test_wrong_needle_fails(tmp_path):
    r = row(tmp_path, "wrong_needle")
    assert not r["pass"] and not r["checks"]["longdoc"]["ok"] and r["checks"]["capital"]["ok"]


def test_server_crash_fails(tmp_path):
    r = row(tmp_path, "die_on_longdoc")
    assert not r["pass"] and "died" in r.get("error", "")


def test_server_that_never_comes_up_fails(tmp_path):
    r = row(tmp_path, "no_health")
    assert not r["pass"] and "exited" in r.get("error", "")


def test_concurrency_answer_checked(tmp_path):
    r = row(tmp_path, "bad_concurrency")
    assert not r["pass"] and not r["checks"]["c_capital"]["ok"]


@pytest.mark.parametrize("text,ok", [
    ("The sea is calm tonight and the boats rest in the harbour.", True),
    ("question question question question question", False),        # one token five times in a row
    ("@@@@ 333 $$$ %%% ### !!! ??? 1234 5678", False),                # mostly not letters
    ("Sea.", False),                                                 # too short
])
def test_plain_sentence_rule(text, ok):
    assert cg.plain(text) is ok


def test_main_exit_code_and_matrix(tmp_path):
    m = tmp_path / "matrix.txt"
    m.write_text("# comment\ngood | FAKE_MODE=good | --model a.gguf\nbad | FAKE_MODE=garbage | --model b.gguf\n")
    out = tmp_path / "out"
    p = subprocess.run([sys.executable, os.path.join(HERE, "..", "coherence_gate.py"), FAKE, str(m), "--out", str(out),
                        "--port", str(port())], capture_output=True, text=True, timeout=120)
    assert p.returncode == 1 and "PASS good" in p.stdout and "FAIL bad" in p.stdout and "1/2 rows" in p.stdout
    p = subprocess.run([sys.executable, os.path.join(HERE, "..", "coherence_gate.py"), FAKE, str(m), "--out", str(out),
                        "--port", str(port()), "--only", "good"], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "coherence gate: PASS (1/1 rows)" in p.stdout
