"""coherence_gate.py: the pass rule, the garbage test, server failures, real-usage checks, and exit codes (fake tqserve, no GPU)."""
import importlib.util, os, socket, subprocess, sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("cg", os.path.join(HERE, "..", "coherence_gate.py"))
cg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cg)
FAKE = os.path.join(HERE, "fake_tqserve.py")


def port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def row(tmp_path, mode, checks=(), args="--model x.gguf", require_reasoning=False, extra_env=""):
    env = f"FAKE_MODE={mode}" + (f" {extra_env}" if extra_env else "")
    r = cg.run_row(FAKE, "m", env, args, port(), str(tmp_path), checks=checks, require_reasoning=require_reasoning)
    r["pass"] = cg.row_passed(r, checks)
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


def test_full_suite_passes(tmp_path):
    r = row(tmp_path, "good", checks=cg.EXTRA_CHECKS, args="--model x.gguf --context 32768 --qsa-from 16384",
            require_reasoning=True)
    assert r["pass"], r
    for k in ("thinking", "sampling_quality", "sampling_seed", "tools_call", "tools_followup",
              "deep_start", "deep_mid", "deep_end"):
        assert r["checks"][k]["ok"], (k, r["checks"].get(k))


@pytest.mark.parametrize("mode,checks,bad_key,req_reason", [
    ("bad_thinking", ("thinking",), "thinking", False),
    ("loop_reasoning", ("thinking",), "thinking", False),
    ("empty_reasoning", ("thinking",), "thinking", True),
    ("nondet_sampling", ("sampling",), "sampling_seed", False),
    ("ignore_seed", ("sampling",), "sampling_quality", False),
    ("garbage_sampling", ("sampling",), "sampling_quality", False),
    ("bad_tool_name", ("tools",), "tools_call", False),
    ("bad_tool_json", ("tools",), "tools_call", False),
    ("bad_tool_followup", ("tools",), "tools_followup", False),
    ("wrong_deep_mid", ("deep",), "deep_mid", False),
])
def test_real_usage_failures(tmp_path, mode, checks, bad_key, req_reason):
    r = row(tmp_path, mode, checks=checks, require_reasoning=req_reason)
    assert not r["pass"] and not r["checks"][bad_key]["ok"], r


def test_empty_reasoning_passes_when_optional(tmp_path):
    r = row(tmp_path, "empty_reasoning", checks=("thinking",), require_reasoning=False)
    assert r["pass"] and r["checks"]["thinking"]["ok"], r


def test_sampling_cache_prompt_and_row_skip_seed(tmp_path):
    r_cp = row(tmp_path, "assert_cache_prompt_false", checks=("sampling",))
    assert r_cp["pass"], r_cp
    spec = cg.parse_checks_spec("full,-sampling_seed", ())
    r_ok = row(tmp_path, "nondet_sampling", checks=spec)
    assert r_ok["pass"] and "sampling_quality" in r_ok["checks"] and "sampling_seed" not in r_ok["checks"], r_ok
    r_bad = row(tmp_path, "ignore_seed", checks=spec)
    assert not r_bad["pass"] and not r_bad["checks"]["sampling_quality"]["ok"], r_bad


@pytest.mark.parametrize("text,ok", [
    ("The sea is calm tonight and the boats rest in the harbour.", True),
    ("question question question question question", False),        # one token five times in a row
    ("@@@@ 333 $$$ %%% ### !!! ??? 1234 5678", False),                # mostly not letters
    ("Sea.", False),                                                 # too short
])
def test_plain_sentence_rule(text, ok):
    assert cg.plain(text) is ok


def test_deep_target_respects_qsa_from_and_health_context():
    t1 = cg.compute_deep_target_tokens(["--qsa-from", "24576"], {"context": 32768}, "auto")
    assert t1 == 26624
    t2 = cg.compute_deep_target_tokens(["--qsa-from", "4096"], {"context": 32768}, "auto")
    assert t2 == 24576
    t3 = cg.compute_deep_target_tokens([], {"context": 16384}, "auto")
    assert t3 == 14336


def test_deep_target_clamps_and_rejects_oversized_explicit():
    assert cg.compute_deep_target_tokens(["--context", "32768", "--qsa-from", "4096", "--np", "4"],
                                         {"context": 8192}, "auto") == 6144
    assert cg.compute_deep_target_tokens([], {"context": 4096}, "auto") == 3456
    assert cg.compute_deep_target_tokens([], {"context": 4096}, "3456") == 3456
    assert cg.compute_deep_target_tokens(["--context", "32768", "--np", "4"], {}, "auto") == 6144
    assert cg.compute_deep_target_tokens(["--context", "32768", "--np", "4", "-kvu"], {}, "auto") == 24576
    assert cg.slot_context(["--context", "16384", "--context", "32768", "--np", "4", "--np", "2"], {}) == 16384
    assert cg.parse_flag_int(["--context", "16384", "--context", "32768"], "--context") == 32768
    assert cg.parse_flag_int(["--np", "4", "--np", "2"], "--np") == 2
    assert cg.parse_flag_int(["--qsa-from", "24576", "--qsa-from", "off"], "--qsa-from") == 0
    assert cg.parse_flag_int(["--context", "16384", "--context"], "--context") == 0
    assert cg.parse_flag_int(["--context", "8192", "--context=16384"], "--context") == 16384
    with pytest.raises(ValueError, match="3000"):
        cg.compute_deep_target_tokens([], {"context": 3000}, "auto")
    with pytest.raises(ValueError, match="8192"):
        cg.compute_deep_target_tokens([], {"context": 8192}, "10240")


def test_main_exit_code_and_matrix(tmp_path):
    m = tmp_path / "matrix.txt"
    m.write_text("# comment\ngood | FAKE_MODE=good | --model a.gguf | full\nbad | FAKE_MODE=garbage | --model b.gguf\n")
    out = tmp_path / "out"
    p = subprocess.run([sys.executable, os.path.join(HERE, "..", "coherence_gate.py"), FAKE, str(m), "--out", str(out),
                        "--port", str(port())], capture_output=True, text=True, timeout=120)
    assert p.returncode == 1 and "PASS good" in p.stdout and "FAIL bad" in p.stdout and "1/2 rows" in p.stdout
    p = subprocess.run([sys.executable, os.path.join(HERE, "..", "coherence_gate.py"), FAKE, str(m), "--out", str(out),
                        "--port", str(port()), "--only", "good", "--suite", "full"], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "coherence gate: PASS (1/1 rows)" in p.stdout
