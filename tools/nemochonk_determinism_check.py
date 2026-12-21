#!/usr/bin/env python3
"""NemoChonk greedy determinism repro: launch tqserve (GPU from CUDA_VISIBLE_DEVICES), send the same prompts
R times each, print per-prompt text sha256 + decode tok/s; repeat for --launches cold launches.
Exit 1 if any prompt produced more than one distinct hash across all launches and repeats."""
import argparse, hashlib, json, os, signal, subprocess, sys, time, urllib.request

PROMPTS = [
    "Write a C++ function that returns the n-th Fibonacci number using iteration, then explain its complexity.",
    "Explain in three paragraphs why the sky is blue, including Rayleigh scattering.",
    "List ten prime numbers greater than 100 and explain how you checked each one.",
]

def post(api, body, timeout=300):
    req = urllib.request.Request(api + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", default=os.path.expanduser("~/models/nemochonk-tq/NemoChonk-Nano-95B-A7B-TQ_Compact.gguf"))
    ap.add_argument("--vram", type=int, default=8192)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--port", type=int, default=18931)
    ap.add_argument("--launches", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--nprompts", type=int, default=3)
    ap.add_argument("--debug", default="")
    ap.add_argument("--log", default="server.log")
    ap.add_argument("--out", default="")
    ap.add_argument("--answers8", default="", help="dir holding eval_nemochonk_8gb.py: use its 8 Answers prompts")
    a = ap.parse_args()
    global PROMPTS
    if a.answers8:
        sys.path.insert(0, a.answers8)
        from eval_nemochonk_8gb import ANSWERS_8_PROMPTS
        PROMPTS = [t for _, t in ANSWERS_8_PROMPTS]
    hashes = {}
    speeds = []
    for li in range(a.launches):
        env = dict(os.environ)
        if a.debug: env["TQLLM_DEBUG"] = a.debug
        else: env.pop("TQLLM_DEBUG", None)
        cmd = [a.exe, "--model", a.model, "--context", str(a.ctx), "--vram-budget", str(a.vram),
               "--host", "127.0.0.1", "--port", str(a.port), "--no-mtp"]
        lf = open(f"{a.log}.{li}", "w")
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        api = f"http://127.0.0.1:{a.port}/v1"
        t0 = time.time()
        try:
            while True:
                if p.poll() is not None: raise SystemExit(f"server died rc={p.returncode}")
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2).read(); break
                except Exception: time.sleep(0.5)
                if time.time() - t0 > 400: raise SystemExit("load timeout")
            print(f"launch {li} ready {time.time()-t0:.1f}s pid={p.pid}", flush=True)
            for r in range(a.repeats):
                for pi, pr in enumerate(PROMPTS[:a.nprompts]):
                    body = {"model": "tqllm", "messages": [{"role": "user", "content": pr}], "max_tokens": a.max_tokens,
                            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
                    t1 = time.time(); j = post(api, body); dt = time.time() - t1
                    msg = j["choices"][0]["message"]; rs = msg.get("reasoning_content") or ""
                    txt = (f"[THINK]{rs}[/THINK]" if rs else "") + (msg.get("content") or "")
                    n = j.get("usage", {}).get("completion_tokens", 0)
                    tm = j.get("timings", {}) or {}
                    tps = tm.get("predicted_per_second") or (n / dt if dt > 0 else 0)
                    h = hashlib.sha256(txt.encode()).hexdigest()[:12]
                    hashes.setdefault(pi, []).append((li, r, h))
                    speeds.append(tps)
                    print(f"L{li} R{r} P{pi} n={n} tps={tps:.1f} h={h} | {txt[:60]!r}", flush=True)
        finally:
            os.killpg(p.pid, signal.SIGTERM)
            try: p.wait(timeout=20)
            except Exception: os.killpg(p.pid, signal.SIGKILL); p.wait()
            lf.close()
    bad = 0; tot = 0; match = 0
    for pi, hs in hashes.items():
        u = sorted(set(h for _, _, h in hs))
        base = hs[0][2]
        for _, _, h in hs[1:]:
            tot += 1; match += (h == base)
        print(f"P{pi}: {len(u)} distinct hashes {u}")
        bad += len(u) > 1
    speeds.sort()
    print(f"SUMMARY matches={match}/{tot} prompts_nondet={bad} median_tps={speeds[len(speeds)//2]:.2f}")
    if a.out:
        json.dump({"hashes": hashes, "matches": match, "total": tot, "speeds": speeds}, open(a.out, "w"), indent=1)
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
