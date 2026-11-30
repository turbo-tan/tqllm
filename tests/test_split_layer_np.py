#!/usr/bin/env python3
"""--split layer with several users (two GPUs): the ranks must agree on every batched step. 11-30, np 8 on 2x RTX 3090:
concurrent requests failed with "the ranks diverged" because each rank sized the step from its own layers' expert banks.
Starts rank 1 on GPU 1 and rank 0 on GPU 0 (--split layer --np 4), sends 4 different prompts at once, then each alone:
every request must answer (no HTTP error) and each concurrent answer must equal the same prompt alone.
Needs TQLLM_TEST_SPLIT_TQFN (a Flash-Next .tqfn manifest; TQLLM_TEST_SPLIT_TOKENIZER optional) and two CUDA GPUs; exit 77
(skipped) otherwise. Usage: test_split_layer_np.py TQSERVE"""
import concurrent.futures as cf, json, os, random, signal, subprocess, sys, tempfile, time, urllib.request

tqserve = sys.argv[1]
tqfn = os.environ.get("TQLLM_TEST_SPLIT_TQFN", "")
if not tqfn or not os.path.exists(tqfn):
    print("skip: TQLLM_TEST_SPLIT_TQFN not set"); sys.exit(77)
gpus = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()
if len(gpus) < 2:
    print("skip: needs two GPUs"); sys.exit(77)
tok = os.environ.get("TQLLM_TEST_SPLIT_TOKENIZER", "")
port, tp_port = random.randint(20000, 29000), random.randint(30000, 39000)
common = [tqserve, "--model", tqfn] + (["--tokenizer", tok] if tok else []) + ["--context", "32768", "--np", "4", "--split", "layer",
                                                                             "--tp-port", str(tp_port)]
logs = tempfile.mkdtemp(prefix="split-np-")
env1 = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[1]); env0 = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[0])
r1 = subprocess.Popen(common + ["--tp-rank", "1", "--tp-peer", "127.0.0.1"], env=env1, stdout=open(f"{logs}/r1.log", "w"),
                      stderr=subprocess.STDOUT, start_new_session=True)
r0 = subprocess.Popen(common + ["--tp-rank", "0", "--host", "127.0.0.1", "--port", str(port)], env=env0,
                      stdout=open(f"{logs}/r0.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)


def stop():
    for p in (r0, r1):
        try: os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError: pass
    for p in (r0, r1):
        try: p.wait(60)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL)


def ask(prompt):
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": 160, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r: return json.load(r)["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e: return "HTTP %d: %s" % (e.code, e.read()[:300].decode(errors="replace"))


try:
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); break
        except Exception:
            if r0.poll() is not None or r1.poll() is not None or time.time() - t0 > 1500:
                print("FAIL: the ranks did not start; logs in", logs); sys.exit(1)
            time.sleep(3)
    prompts = ["Explain in a short paragraph why the sky looks blue at noon and red at sunset.",
               "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
               "List five practical tips for keeping a sourdough starter healthy, one line each.",
               "A train leaves at 09:40 and arrives at 13:05. How long is the trip? Show the steps briefly."]
    with cf.ThreadPoolExecutor(4) as ex: together = list(ex.map(ask, prompts))
    alone = [ask(p) for p in prompts]
    errors = [t for t in together + alone if t.startswith("HTTP ")]
    if errors:
        print("FAIL: requests failed:", errors[0], "; logs in", logs); sys.exit(1)
    diff = [i for i in range(4) if together[i] != alone[i]]
    if diff:
        print(f"FAIL: {len(diff)} of 4 concurrent answers differ from the same prompt alone (prompts {diff}); logs in", logs)
        sys.exit(1)
    print("split-layer np 4: 4 concurrent answers, no error, each equal to its prompt alone")
finally:
    stop()
