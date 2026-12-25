"""tqSense readouts over HTTP (tqserve + a tqSense GGUF): a readout at position i equals a one-token logprob_token_ids
request on prompt[:i + 1] (one prefill, many readouts). Bit-exact wherever both prefills run the same kernels on row i: the
last position of the same prompt (any mode), and mode base on chunks up to the native-GEMM crossover. tqserve measures that
limit at load and logs it (348 columns on a 3090, 295 on a 5060 Ti), and the test takes its prompt length from there. Two
engine kernels give a row a value that depends on the chunk's column count, so there the two requests differ by rounding
only (bounded by TOL): the dequant + cuBLAS projections past the crossover, and in mode decide the LoRA add-on's cuBLAS
GEMMs (lora_apply_gemm, from 17 columns), whose algorithm cuBLAS picks per shape. A list of prompts answers exactly like
the prompts one by one. Needs TQLLM_TQSENSE_GGUF; exit 77 = skipped. Prints the max abs log-prob difference per regime.

  python3 tests/test_tqsense_readouts_live.py PATH/TO/tqserve"""
import json, os, random, re, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request

TOL = float(os.environ.get("TQLLM_READOUT_TOL", "0.1"))


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def post(base, body):
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def one_token(base, prompt, ids, mode="decide"):
    st, r = post(base, {"prompt": prompt, "max_tokens": 1, "logprobs": 0, "logprob_token_ids": ids, "mode": mode})
    assert st == 200, (st, r)
    return [e["logprob"] for e in r["choices"][0]["logprobs"]["tqllm_token_logprobs"]]


def readouts(base, prompt, ro, mode="decide"):
    st, r = post(base, {"prompt": prompt, "max_tokens": 1, "readouts": ro, "mode": mode})
    if st != 200 or "readouts" not in r["choices"][0]:
        raise SystemExit(f"FAIL: no readouts in the response ({st}): {json.dumps(r)[:300]}")
    return r["choices"][0]["readouts"]


# Longest chunk that every projection still reads without dequant + cuBLAS. A load can measure more than once (buffers
# made smaller): the lowest value holds for the last one too.
def native_limit(log):
    found = [int(n) for n in re.findall(r"^tqllm: prefill .* up to (\d+) columns$", log, re.M)]
    return min(found) if found else None


def main():
    gguf = os.environ.get("TQLLM_TQSENSE_GGUF")
    if not gguf:
        print("tqsense readouts live: skipped (set TQLLM_TQSENSE_GGUF)")
        return 77
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    log = tempfile.NamedTemporaryFile()
    srv = subprocess.Popen([sys.argv[1], "--model", gguf, "--host", "127.0.0.1", "--port", str(port), "--np", "2",
                            "--context", "8192", "--max-tokens", "8"], stdout=subprocess.DEVNULL, stderr=log)
    rng = random.Random(7)
    failures = []
    try:
        for _ in range(900):
            try:
                urllib.request.urlopen(base + "/health", timeout=5).read()
                break
            except OSError:
                if srv.poll() is not None:
                    raise SystemExit("FAIL: tqserve exited while loading")
                time.sleep(1)
        with open(log.name, errors="replace") as f:
            limit = native_limit(f.read())
        if limit is None or limit < 24:
            raise SystemExit(f"FAIL: no usable native prefill limit in the load log ({limit})")
        n_native = min(300, limit)
        print(f"native prefill up to {limit} columns on this GPU, exact check with {n_native}")
        cands = [32, 33, 34, 35, 15, 16, 17, 18]  # A B C D 0 1 2 3 (Qwen ids)
        # (mode, regime, prompt length, positions, exact)
        regimes = [("base", "verify (<= 16 tokens)", 16, [0, 3, 9, 15], True),
                   ("base", f"native columns (17..{n_native})", n_native,
                    sorted({p for p in (16, 17, 40, 128, 211) if p < n_native} | {n_native - 1}), True),
                   ("base", "dequant + cuBLAS (> 348)", 700, [16, 349, 420, 699], False),
                   ("decide", "verify (<= 16 tokens)", 16, [0, 3, 9, 15], True),
                   ("decide", "LoRA cuBLAS (17..300)", 300, [16, 17, 40, 128, 211, 299], False),
                   ("decide", "LoRA + dequant cuBLAS (> 348)", 700, [16, 349, 420, 699], False)]
        prompts = []
        for mode, name, n, pos, exact in regimes:
            prompt = [rng.randrange(200, 120000) for _ in range(n)]
            if mode == "decide":
                prompts.append((prompt, pos))
            got = readouts(base, prompt, [{"pos": p, "ids": cands} for p in pos], mode)
            worst = 0.0
            for p, g in zip(pos, got):
                assert g["pos"] == p and [e["id"] for e in g["logprobs"]] == cands
                ref = one_token(base, prompt[:p + 1], cands, mode)
                worst = max(worst, max(abs(a["logprob"] - b) for a, b in zip(g["logprobs"], ref)))
            last = readouts(base, prompt, [{"pos": n - 1, "ids": cands}], mode)[0]["logprobs"]
            d_last = max(abs(a["logprob"] - b) for a, b in zip(last, one_token(base, prompt, cands, mode)))
            print(f"{mode} {name}: {len(pos)} readouts, max |readout - one-token request on prompt[:i + 1]| = {worst:.3g}"
                  f"; last position vs one-token on the same prompt = {d_last:.3g}")
            if d_last != 0:
                failures.append(f"{mode} {name}: last-position readout differs from the one-token request ({d_last:.3g})")
            if worst > (0.0 if exact else TOL):
                failures.append(f"{mode} {name}: {worst:.3g} > {0.0 if exact else TOL}")
        # a list of prompts: each choice equals its prompt alone (same path, so the same bits)
        st, r = post(base, {"prompt": [p for p, _ in prompts], "max_tokens": 1, "mode": "decide",
                            "readouts": [[{"pos": q, "ids": cands} for q in pos] for _, pos in prompts]})
        assert st == 200, (st, r)
        for k, (prompt, pos) in enumerate(prompts):
            alone = readouts(base, prompt, [{"pos": q, "ids": cands} for q in pos])
            if r["choices"][k]["index"] != k or r["choices"][k]["readouts"] != alone:
                failures.append(f"batch choice {k} differs from its prompt alone")
        print(f"batch of {len(prompts)} prompts: {'same as one by one' if not any('batch' in f for f in failures) else 'DIFFERS'}")
        for bad in ([{"pos": 16, "ids": [32]}], [{"pos": 0, "ids": [10 ** 9]}]):
            st, _ = post(base, {"prompt": prompts[0][0], "max_tokens": 1, "readouts": bad, "mode": "decide"})
            if st == 200:
                failures.append(f"an invalid readout {bad} was answered")
    finally:
        srv.terminate()
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()
    for f in failures:
        print("FAIL:", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
