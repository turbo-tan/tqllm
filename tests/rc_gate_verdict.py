# tools/rc_gate.py verdict and end-to-end parity checks (greedy, multi-long, thinking, seeded sampling, tool_calls).
import os, socket, stat, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from rc_gate import verdict  # noqa: E402

failures = 0


def check(ok, what):
    global failures
    if not ok:
        print("FAIL", what)
        failures += 1


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def make_wrapper(path, mode):
    fake = REPO / "tools/tests_coherence/fake_tqserve.py"
    path.write_text(f"#!/bin/sh\nexport FAKE_MODE={mode}\nexec {sys.executable} {fake} \"$@\"\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


# 1. Pure verdict() unit tests (backwards-compatible 6-arg + extended real-usage args).
check(not verdict(True, True, -6.0, 100 * (1 - 4.9 / 67.1), 3.0, 8.0),
      "long decode 67.1 -> 4.9 fails while chats gain 6 %")
check(verdict(True, True, -2.2, -1.7, 3.0, 8.0), "faster chats and long decode pass")
check(not verdict(True, True, 4.0, 0.0, 3.0, 8.0), "chat loss above the limit fails")
check(not verdict(False, True, 0.0, 0.0, 3.0, 8.0), "different text fails")
check(not verdict(True, False, 0.0, 0.0, 3.0, 8.0), "different long text fails")
check(not verdict(True, True, 0.0, 0.0, 3.0, 8.0, thinking_same=False), "different thinking fails")
check(not verdict(True, True, 0.0, 0.0, 3.0, 8.0, thinking_loss=4.0), "thinking decode loss above limit fails")
check(not verdict(True, True, 0.0, 0.0, 3.0, 8.0, sampling_same=False), "different sampling fails")
check(not verdict(True, True, 0.0, 0.0, 3.0, 8.0, sampling_loss=4.0), "sampling decode loss above limit fails")
check(not verdict(True, True, 0.0, 0.0, 3.0, 8.0, tools_same=False), "different tool_calls fails")
check(verdict(True, True, 1.0, 2.0, 3.0, 8.0, thinking_same=True, thinking_loss=1.5,
              sampling_same=True, sampling_loss=2.0, tools_same=True),
      "all real-usage streams identical within loss budget pass")
check(not verdict(True, True, 0.0, -5.0, 3.0, 8.0, long_losses=[-25.0, 15.0]),
      "single collapsed long prompt fails even when another long prompt gained more")
check(verdict(True, True, 0.0, 4.0, 3.0, 8.0, long_losses=[-2.0, 4.0]),
      "all long prompts within max_long_loss pass")

# 2. End-to-end rc_gate.py checks against fake_tqserve.py (CPU only, no GPU).
with tempfile.TemporaryDirectory() as tmp:
    tdir = Path(tmp)
    pdir = tdir / "prompts"
    pdir.mkdir()
    (pdir / "01.txt").write_text("What is the capital of France?")
    (pdir / "02.txt").write_text("What is 17 * 23?")
    lp1 = tdir / "long1.txt"
    lp2 = tdir / "long2.txt"
    lp1.write_text("LONG_PROMPT_ONE context body")
    lp2.write_text("LONG_PROMPT_TWO context body")
    old_bin = make_wrapper(tdir / "old_srv", "good")

    def run_rc(new_mode, tag):
        new_bin = make_wrapper(tdir / f"new_{tag}", new_mode)
        out = tdir / f"out_{tag}"
        cmd = [
            sys.executable, str(REPO / "tools/rc_gate.py"),
            "--old", old_bin, "--new", new_bin,
            "--prompts", str(pdir),
            "--long-prompt", str(lp1), "--long-prompt", str(lp2),
            "--thinking", "--sampling", "--tools-check",
            "--arm", "fake|--model x.gguf",
            "--port", str(free_port()),
            "--out", str(out),
        ]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    r_ok = run_rc("good", "ok")
    check(r_ok.returncode == 0 and "RC_GATE PASS" in r_ok.stdout and "long[0]" in r_ok.stdout and "long[1]" in r_ok.stdout,
          f"identical builds pass all modes ({r_ok.returncode}: {r_ok.stdout!r} {r_ok.stderr!r})")

    # Default requests must not inject reasoning_effort, and sampling requests must pass cache_prompt=false.
    r_no_re = run_rc("forbid_default_reasoning_effort", "no_re")
    check(r_no_re.returncode == 0 and "RC_GATE PASS" in r_no_re.stdout,
          f"default rc_gate requests must not send reasoning_effort ({r_no_re.returncode}: {r_no_re.stdout!r})")
    r_cp = run_rc("assert_cache_prompt_false", "cp_false")
    check(r_cp.returncode == 0 and "RC_GATE PASS" in r_cp.stdout,
          f"sampling rc_gate requests must send cache_prompt=false ({r_cp.returncode}: {r_cp.stdout!r})")

    for mode, expected_token in [
        ("diff_reasoning", "think"),
        ("diff_sampling", "samp"),
        ("nondet_sampling", "samp"),
        ("diff_tools", "tools"),
        ("diff_long2", "long DIFFERS"),
        ("slow_long2", "long[1]"),
    ]:
        r_bad = run_rc(mode, mode)
        check(r_bad.returncode == 1 and "RC_GATE FAIL" in r_bad.stdout and expected_token in r_bad.stdout,
              f"{mode} must fail rc_gate ({r_bad.returncode}: {r_bad.stdout!r})")

print("rc_gate verdict:", "FAIL" if failures else "PASS")
sys.exit(1 if failures else 0)
