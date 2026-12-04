"""Opt-in real-server test of a tqSense GGUF's modes (tools/convert/tqsense): run where the files are, one server at a time.

  TQSENSE_TQSERVE  the tqserve binary            TQSENSE_GGUF        the tqSense file (a causal mode named "decide")
  TQSENSE_BASE     its base alone (tqsense_merge.py FILE base OUT)
  TQSENSE_MERGED   its decide mode merged (tqsense_merge.py FILE decide OUT): dequantised base + B A, BF16
  TQSENSE_PORT     (default 18731)

The test starts each server itself (np 1, then np 2 for the tqSense file), asks every prompt for the first token's logprobs
(top 20 and a fixed set of token ids) and a short greedy continuation, and checks:
  - mode "base" (every add-on at scale 0) equals the base alone bit for bit (logprobs and text), before and after decide
    requests on the same server (no state left behind by a mode switch);
  - mode "decide" equals the merged model within the tolerance of two matmul paths (same top token, max |logprob diff| over
    the probable tokens below TOL_NAT), and the same mode asked twice gives the same bits;
  - --np 2 with the two modes running at once in the two slots gives each request the np 1 answer of its own mode, and a
    prompt the other mode just ran in that slot is not resumed from that mode's kept state (prompt cache on).
"""
import concurrent.futures as cf
import json
import os
import signal
import subprocess
import sys
import time
import unittest
import urllib.request

BIN = os.environ.get("TQSENSE_TQSERVE", "")
FILE = os.environ.get("TQSENSE_GGUF", "")
BASE = os.environ.get("TQSENSE_BASE", "")
MERGED = os.environ.get("TQSENSE_MERGED", "")
PORT = int(os.environ.get("TQSENSE_PORT", "18731"))
TOL_NAT = float(os.environ.get("TQSENSE_TOL", "0.15"))
IDS = list(range(15, 15 + 48)) + [220, 271, 279, 315, 323, 330, 374, 382, 389, 400, 438, 449, 525, 553, 594, 624]
PROMPTS = [
    "<|im_start|>user\nWhich is larger, 17 or 71? Answer with the number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "The three primary colours of light are",
    "<|im_start|>user\nA company beat earnings estimates by 20% and raised guidance. Is the news positive, negative or neutral? "
    "Answer with one word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
]


class Server:
    def __init__(self, model, np_=1, extra=("--prompt-cache", "on")):  # the cache on at np 1 too: np 2 numerics
        self.log = open(os.path.join(os.environ.get("TMPDIR", "/tmp"), f"tqsense_live_{PORT}.log"), "a")
        cmd = [BIN, "--model", model, "--port", str(PORT), "--np", str(np_), "--context", str(8192 * np_), "--max-tokens", "64", *extra]
        self.log.write("$ " + " ".join(cmd) + "\n"); self.log.flush()
        self.p = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while True:
            if self.p.poll() is not None:
                raise RuntimeError(f"tqserve exited ({self.p.returncode}); see {self.log.name}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if json.load(r).get("status") == "ok":
                        break
            except OSError:
                pass
            if time.time() - t0 > 900:
                raise RuntimeError("tqserve did not come up")
            time.sleep(2)

    def stop(self):
        os.killpg(self.p.pid, signal.SIGTERM)
        try:
            self.p.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(self.p.pid, signal.SIGKILL)
            self.p.wait()
        self.log.close()


def ask(prompt, mode=None, max_tokens=1):
    body = {"model": "x", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "logprobs": 20, "logprob_token_ids": IDS}
    if mode:
        body["mode"] = mode
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        m = json.load(r)
    c = m["choices"][0]
    lp = c["logprobs"]
    asked = {e["id"]: e["logprob"] for e in lp["tqllm_token_logprobs"]}
    return {"text": c["text"], "token": lp["tokens"][0], "logprob": lp["token_logprobs"][0], "top": lp["top_logprobs"][0], "asked": asked}


def run_all(mode=None, max_tokens=24):
    return [(ask(p, mode), ask(p, mode, max_tokens)["text"]) for p in PROMPTS]


def diff(a, b):
    """max |logprob difference| over the tokens either side puts above e^-6, the asked ids included"""
    worst = 0.0
    for k in set(a["asked"]) & set(b["asked"]):
        if max(a["asked"][k], b["asked"][k]) > -6:
            worst = max(worst, abs(a["asked"][k] - b["asked"][k]))
    for k in set(a["top"]) & set(b["top"]):
        if max(a["top"][k], b["top"][k]) > -6:
            worst = max(worst, abs(a["top"][k] - b["top"][k]))
    return worst


@unittest.skipUnless(BIN and FILE and BASE and MERGED, "set TQSENSE_TQSERVE, TQSENSE_GGUF, TQSENSE_BASE, TQSENSE_MERGED")
class TqSenseModes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = Server(BASE); cls.base = run_all(); s.stop()
        cls.merged, cls.merged_error = None, ""
        try:  # the merged reference (BF16 matrices) must not take the other checks down with it
            s = Server(MERGED)
            try:
                cls.merged = run_all()
            finally:
                s.stop()
        except Exception as e:  # noqa: BLE001
            cls.merged_error = str(e)
        s = Server(FILE)
        try:
            cls.m_base = run_all("base")
            cls.m_decide = run_all("decide")
            cls.m_base2 = run_all("base")
            cls.m_decide2 = run_all("decide")
            cls.default = run_all()
        finally:
            s.stop()
        s = Server(FILE, 2)
        try:
            with cf.ThreadPoolExecutor(2) as ex:  # the two modes at once, in the two slots, both orders
                cls.mixed = [list(ex.map(lambda pm: (ask(pm[0], pm[1]), ask(pm[0], pm[1], 24)["text"]),
                                         [(p, m), (q, n)])) for p, q in zip(PROMPTS, PROMPTS[1:] + PROMPTS[:1])
                             for m, n in (("decide", "base"), ("base", "decide"))]
            # one prompt in decide, then the same prompt in base (the slot holds decide's kept state of it)
            cls.cache = [(ask(p, "decide"), ask(p, "base")) for p in PROMPTS]
        finally:
            s.stop()
        if cls.merged:
            print("\ntqsense-live: decide vs merged max |logprob diff| per prompt: " +
                  ", ".join(f"{diff(a[0], b[0]):.4f}" for a, b in zip(cls.m_decide, cls.merged)), file=sys.stderr)
            print("tqsense-live: decide vs merged greedy 24-token text equal: " +
                  ", ".join(str(a[1] == b[1]) for a, b in zip(cls.m_decide, cls.merged)), file=sys.stderr)
        print("tqsense-live: decide vs base max |logprob diff| per prompt: " +
              ", ".join(f"{diff(a[0], b[0]):.4f}" for a, b in zip(cls.m_decide, cls.base)), file=sys.stderr)

    def test_base_mode_is_the_base_bit_for_bit(self):
        for i, (b, m, m2, d) in enumerate(zip(self.base, self.m_base, self.m_base2, self.default)):
            with self.subTest(prompt=i):
                self.assertEqual(m, b, "mode base differs from the base alone")
                self.assertEqual(m2, b, "mode base after decide requests differs (state left by the switch)")
                self.assertEqual(d, b, "a request without a mode is not the base")

    def test_decide_mode_is_the_merged_model(self):
        if not self.merged:
            self.fail("the merged reference did not serve: " + self.merged_error)
        for i, (d, d2, mg) in enumerate(zip(self.m_decide, self.m_decide2, self.merged)):
            with self.subTest(prompt=i):
                self.assertEqual(d, d2, "decide asked twice differs")
                self.assertEqual(d[0]["token"], mg[0]["token"], "decide picks another first token than the merged model")
                self.assertLess(diff(d[0], mg[0]), TOL_NAT)
                self.assertNotEqual(d[0]["asked"], self.base[i][0]["asked"], "decide gives the base's logprobs (add-on not applied)")

    def test_two_slots_two_modes(self):
        k = 0
        for p, q in zip(range(len(PROMPTS)), list(range(1, len(PROMPTS))) + [0]):
            for m, n in (("decide", "base"), ("base", "decide")):
                want = {"decide": self.m_decide, "base": self.m_base}
                got = self.mixed[k]; k += 1
                with self.subTest(prompts=(p, q), modes=(m, n)):
                    self.assertEqual(got[0][0], want[m][p][0], "np 2 first-token logprobs differ from np 1 of the same mode")
                    self.assertEqual(got[1][0], want[n][q][0], "np 2 first-token logprobs differ from np 1 of the same mode")
                    self.assertEqual(got[0][1], want[m][p][1], "np 2 greedy text differs from np 1 of the same mode")
                    self.assertEqual(got[1][1], want[n][q][1], "np 2 greedy text differs from np 1 of the same mode")

    def test_kept_state_not_reused_across_modes(self):
        for i, (d, b) in enumerate(self.cache):
            with self.subTest(prompt=i):
                self.assertEqual(d, self.m_decide[i][0])
                self.assertEqual(b, self.m_base[i][0], "base after decide on the same prompt resumed decide's state")


if __name__ == "__main__":
    unittest.main()
