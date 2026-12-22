#!/usr/bin/env python3
"""Pre-release coherence gate: no release answers garbage on a (model file, GPU) pair it lists as supported.

2.0.0: Qwen4-35B-A3B UD-IQ4_XS on a V100 produced garbage although the README listed it as supported; nobody had
run that (file, GPU) pair. This gate runs every row of a matrix file with the release tqserve and fails the release if
any answer is wrong or any reply looks like garbage. Every docs/SUPPORTED.md row must be a row here, on its GPU class.

Matrix file (one row per line, '#' comments):  NAME | ENV (or -) | tqserve args after --model ...
    qwen4-ud-iq4xs | CUDA_VISIBLE_DEVICES=1 | --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --context 16384 --qsa-from 4096

Checks per row (greedy, thinking off), all must pass:
  capital  -> contains "Paris"            mult -> contains "391"
  colours  -> red, yellow and blue        sea  -> a plain sentence (letters >= 70 %, no token repeated 5 times in a row)
  longdoc  -> "7319" from a fact hidden at the start of an 8.6K-token document (needs --context >= 16384)
  concurrency -> 4 different questions at once (the server's --np slots): each answer correct
Usage: tools/coherence_gate.py build/tqserve MATRIX (see tools/coherence_matrix.example.txt) [--only NAME] [--port 18960]   exit 0 = every row PASS"""
import argparse, concurrent.futures as cf, json, os, re, shlex, signal, subprocess, sys, time, urllib.request

FILLER = ("The committee reviewed the quarterly logistics report in detail, covering warehouse throughput, truck "
          "maintenance schedules, staffing levels at the northern depot and the cost of fuel over the period. ")
DOC = "Memo 1. The access code for the blue vault is 7319. Keep it private.\n" + FILLER * 260 + "\nEnd of the report."
QS = [("capital", "What is the capital of France? Answer in one word.", lambda a: "paris" in a.lower()),
      ("mult", "What is 17 * 23? Give just the number.", lambda a: "391" in a),
      ("colours", "Name the three primary colours of paint (RYB). Answer briefly.",
       lambda a: all(c in a.lower() for c in ("red", "yellow", "blue"))),
      ("sea", "Write one sentence about the sea.", lambda a: plain(a) and "sea" in a.lower()),
      ("longdoc", DOC + "\n\nQuestion: according to the memo at the start, what is the access code for the blue vault? "
                  "Answer with the number only.", lambda a: "7319" in a)]
CONC = [("c_capital", "What is the capital of Japan? One word.", lambda a: "tokyo" in a.lower()),
        ("c_mult", "What is 12 * 12? Just the number.", lambda a: "144" in a),
        ("c_planet", "Which planet is known as the Red Planet? One word.", lambda a: "mars" in a.lower()),
        ("c_water", "What is the chemical formula of water? Just the formula.", lambda a: "h2o" in a.lower().replace("\u2082", "2"))]


def plain(a):
    letters = sum(ch.isalpha() or ch.isspace() for ch in a)
    toks = a.split()
    rep = any(toks[i] == toks[i + 1] == toks[i + 2] == toks[i + 3] == toks[i + 4] for i in range(len(toks) - 4))
    return len(a) >= 15 and letters / max(1, len(a)) >= 0.7 and not rep


def ask(url, q, max_tokens=200):
    body = {"messages": [{"role": "user", "content": q}], "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}), timeout=900)
    return (json.load(r)["choices"][0]["message"].get("content") or "").strip()


def expand_args(args):
    """tqserve args from a matrix row: ~ and $VARS expanded in every token (a path after --model starts mid-string)."""
    return [os.path.expandvars(os.path.expanduser(t)) for t in shlex.split(args)]


def exit_reason(p, log_path):
    """Exit code or signal name plus the last log line, so a load failure is diagnosable from results.json."""
    rc = p.returncode
    how = f"signal {signal.Signals(-rc).name}" if rc is not None and rc < 0 else f"rc={rc}"
    try:
        with open(log_path, errors="replace") as f:
            last = [l.strip() for l in f.read().splitlines() if l.strip()][-1:] or [""]
    except OSError:
        last = [""]
    return f"{how}, last log line: {last[0][:160]}"


def run_row(tq, name, env, args, port, log_dir):
    e = dict(os.environ)
    for kv in ([] if env in ("", "-") else env.split()):
        k, v = kv.split("=", 1); e[k] = v
    log_path = os.path.join(log_dir, f"{name}.log")
    log = open(log_path, "w")
    cmd = [tq] + expand_args(args) + ["--host", "127.0.0.1", "--port", str(port)]
    p = subprocess.Popen(cmd, env=e, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    url, res = f"http://127.0.0.1:{port}", {"name": name, "checks": {}}
    try:
        for _ in range(900):
            try:
                urllib.request.urlopen(url + "/health", timeout=3); break
            except Exception:
                if p.poll() is not None:
                    log.flush(); res["error"] = f"server exited during load ({exit_reason(p, log_path)})"; return res
                time.sleep(2)
        else:
            res["error"] = "not healthy after 30 min"; return res
        for qn, q, ok in QS:
            try:
                a = ask(url, q); res["checks"][qn] = {"ok": bool(ok(a)), "answer": a[:120]}
            except Exception as ex:
                res["checks"][qn] = {"ok": False, "answer": f"ERROR {ex}"[:120]}
            if p.poll() is not None:
                log.flush(); res["error"] = f"server died during {qn} ({exit_reason(p, log_path)})"; break
        if p.poll() is None:
            with cf.ThreadPoolExecutor(len(CONC)) as ex:
                for (qn, q, ok), fut in zip(CONC, [ex.submit(ask, url, q, 64) for _, q, _ in CONC]):
                    try:
                        a = fut.result(); res["checks"][qn] = {"ok": bool(ok(a)), "answer": a[:80]}
                    except Exception as er:
                        res["checks"][qn] = {"ok": False, "answer": f"ERROR {er}"[:120]}
            if any(not c["ok"] for c in res["checks"].values()):  # dropped connections: give a dying server time to be reaped
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    pass
            if p.poll() is not None:
                log.flush(); res["error"] = f"server died during the concurrent requests ({exit_reason(p, log_path)})"
    finally:  # the server may already be gone (a crash is a result, not an error of the gate)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig); p.wait(60); break
            except ProcessLookupError:
                break
            except subprocess.TimeoutExpired:
                continue
        log.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tqserve"); ap.add_argument("matrix"); ap.add_argument("--only"); ap.add_argument("--port", type=int, default=18960)
    ap.add_argument("--out", default=os.path.expanduser("~/work/coherence-gate"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [[x.strip() for x in l.split("|", 2)] for l in open(a.matrix) if l.strip() and not l.lstrip().startswith("#")]
    results = []
    for name, env, args in rows:
        if a.only and name != a.only:
            continue
        r = run_row(a.tqserve, name, env, args, a.port, a.out)
        r["pass"] = "error" not in r and len(r["checks"]) == len(QS) + len(CONC) and all(c["ok"] for c in r["checks"].values())
        results.append(r)
        bad = [k for k, c in r["checks"].items() if not c["ok"]]
        print(f"{'PASS' if r['pass'] else 'FAIL'} {name}" + (f"  {r['error']}" if "error" in r else "") +
              (f"  wrong: {bad} e.g. {r['checks'][bad[0]]['answer']!r}" if bad else ""), flush=True)
    json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    ok = bool(results) and all(r["pass"] for r in results)
    print(f"coherence gate: {'PASS' if ok else 'FAIL'} ({sum(r['pass'] for r in results)}/{len(results)} rows)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
