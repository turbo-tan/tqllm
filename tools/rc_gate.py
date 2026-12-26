#!/usr/bin/env python3
"""Release-candidate gate: an old and a new tqserve build, same model and prompts, on one GPU.

For every --arm (a tqserve argument string) it starts each build in turn (ABAB with --rounds 2), sends every prompt twice
(greedy, the second pass is the measured one) plus optional long prompts (--long-prompt, repeatable), and checks:
  - the new build's text equals the old build's, byte for byte (pass 2 and every long prompt);
  - the new build's mean chat decode is not below the old one's by more than --max-loss percent, nor its long-prompt
    decode by more than --max-long-loss percent;
Optional real-usage parity checks (all compared byte-for-byte between --old and --new):
  --thinking    : enable_thinking=True with seeded sampling; compares (reasoning_content, content) + decode speed
  --sampling    : temperature > 0 with fixed seed (exercises sampler and MTP under --drafter auto); compares content,
                  checks seeded repeatability on --new, and checks decode speed
  --tools-check : compares (finish_reason, content, canonical tool_calls) on structured tool-calling prompts
--np-check N runs the new build at --np 1 and at --np N with N different prompts sent at once: each answer must equal its
--np 1 answer, and the N answers must differ from each other.
Exit status 1 if any check fails. Example:
  tools/rc_gate.py --old build-old/tqserve --new build/tqserve --prompts prompts/ \\
      --arm "27B nospec|--model Qwen3.8-27B-TQ4_L.gguf" --arm "27B dflash2|--model Qwen3.8-27B-TQ4_L.gguf -md DFlash2.gguf"
"""
import argparse, concurrent.futures, hashlib, json, os, shlex, signal, subprocess, sys, time, urllib.request

DEFAULT_TOOL_CASES = [
    {
        "messages": [{"role": "user", "content": "Use the tool to check the weather in Lyon in celsius."}],
        "tools": [{"type": "function", "function": {
            "name": "get_weather",
            "description": "Get weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        }}],
    },
    {
        "messages": [{"role": "user", "content": "Convert 42 EUR to USD using the currency tool."}],
        "tools": [{"type": "function", "function": {
            "name": "convert_currency",
            "description": "Convert money between currencies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        }}],
    },
]


def verdict(same, long_same, loss, long_loss, max_loss, max_long_loss,
            thinking_same=True, thinking_loss=0.0, sampling_same=True, sampling_loss=0.0, tools_same=True,
            long_losses=None):
    """One arm passes when every compared output is byte-identical and no measured decode stream (including each
    long prompt individually) lost more than its limit (a long decode of 67.1 -> 4.9 once passed on the chats alone)."""
    per_long_ok = all(ll <= max_long_loss for ll in long_losses) if long_losses is not None else (long_loss <= max_long_loss)
    return (same and long_same and thinking_same and sampling_same and tools_same and
            loss <= max_loss and long_loss <= max_long_loss and per_long_ok and
            thinking_loss <= max_loss and sampling_loss <= max_loss)


def canonical_tool_calls(tool_calls):
    out = []
    for tc in tool_calls or []:
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        raw_args = fn.get("arguments", "")
        if isinstance(raw_args, str):
            try:
                norm_args = json.dumps(json.loads(raw_args), sort_keys=True, separators=(",", ":"))
            except Exception:
                norm_args = raw_args
        else:
            norm_args = json.dumps(raw_args, sort_keys=True, separators=(",", ":"))
        out.append((name, norm_args))
    return out


def request(port, text, max_tokens, timeout=3600, *, thinking=False, temperature=0, top_p=None, top_k=None,
            seed=None, tools=None, messages=None, cache_prompt=None, detailed=False):
    body = {
        "model": "x",
        "messages": messages if messages is not None else [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    if seed is not None:
        body["seed"] = seed
    if tools is not None:
        body["tools"] = tools
    if cache_prompt is not None:
        body["cache_prompt"] = bool(cache_prompt)
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=timeout))
    t = d.get("timings", {})
    ch = d["choices"][0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    tps = float(t.get("predicted_per_second", 0.0))
    prompt_s = float(t.get("prompt_ms", 0.0)) / 1000
    if not detailed:
        return content, tps, prompt_s
    return {
        "content": content,
        "reasoning_content": msg.get("reasoning_content") or "",
        "tool_calls": canonical_tool_calls(msg.get("tool_calls")),
        "finish_reason": ch.get("finish_reason") or "",
        "tps": tps,
        "prompt_s": prompt_s,
    }


class Server:
    def __init__(self, binary, args, port, log):
        self.port = port
        self.log_f = open(log, "w")
        self.p = subprocess.Popen([binary] + shlex.split(args) + ["--host", "127.0.0.1", "--port", str(port)],
                                  stdout=self.log_f, stderr=subprocess.STDOUT, start_new_session=True)
        for attempt in range(1220):
            try:
                urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2); return
            except Exception:
                if self.p.poll() is not None:
                    self.log_f.close()
                    raise RuntimeError("server exited at start, see " + log)
                time.sleep(0.1 if attempt < 20 else 1)
        self.stop()
        raise RuntimeError("server did not start, see " + log)

    def stop(self):
        try:
            os.killpg(self.p.pid, signal.SIGINT); self.p.wait(30)
        except Exception:
            try:
                os.killpg(self.p.pid, signal.SIGKILL); self.p.wait()
            except Exception:
                pass
        finally:
            try:
                self.log_f.close()
            except Exception:
                pass


def run_arm(binary, args, port, prompts, long_prompts, max_tokens, log, *,
            thinking=False, thinking_max_tokens=4096, thinking_temp=0.6,
            sampling=False, sampling_temp=1.0, sampling_top_p=0.95, sampling_top_k=20,
            seed=42, tool_cases=None, check_sampling_repeat=False):
    s = Server(binary, args, port, log)
    try:
        for t in prompts:
            request(port, t, max_tokens)  # pass 1 (warm-up)
        texts, speeds = [], []
        for t in prompts:
            text, tps, _ = request(port, t, max_tokens); texts.append(text); speeds.append(tps)
        longs = [request(port, lp, 128) for lp in long_prompts]
        think_out, think_speeds = [], []
        if thinking:
            for idx, t in enumerate(prompts):
                r = request(port, t, thinking_max_tokens, thinking=True, temperature=thinking_temp,
                            top_p=0.95, top_k=20, seed=seed + idx, detailed=True)
                think_out.append((r["reasoning_content"], r["content"]))
                think_speeds.append(r["tps"])
        samp_out, samp_speeds = [], []
        samp_repeat_ok = True
        if sampling:
            for idx, t in enumerate(prompts):
                r = request(port, t, max_tokens, thinking=False, temperature=sampling_temp,
                            top_p=sampling_top_p, top_k=sampling_top_k, seed=seed + idx,
                            cache_prompt=False, detailed=True)
                samp_out.append(r["content"])
                samp_speeds.append(r["tps"])
            if check_sampling_repeat and prompts:
                r_rep = request(port, prompts[0], max_tokens, thinking=False, temperature=sampling_temp,
                                top_p=sampling_top_p, top_k=sampling_top_k, seed=seed,
                                cache_prompt=False, detailed=True)
                samp_repeat_ok = (r_rep["content"] == samp_out[0])
        tools_out = []
        if tool_cases:
            for tc in tool_cases:
                r = request(port, "", 256, thinking=False, temperature=0,
                            messages=tc["messages"], tools=tc["tools"], detailed=True)
                tools_out.append((r["finish_reason"], r["content"], r["tool_calls"]))
    finally:
        s.stop()
    return {
        "texts": texts,
        "speeds": speeds,
        "longs": longs,
        "thinking": think_out,
        "thinking_speeds": think_speeds,
        "sampling": samp_out,
        "sampling_speeds": samp_speeds,
        "sampling_repeat_ok": samp_repeat_ok,
        "tools": tools_out,
    }


def mean_speed(rounds_list, key):
    vals = [sum(x[key]) / len(x[key]) for x in rounds_list if x[key]]
    return sum(vals) / len(vals) if vals else 0.0


def per_long_speeds(rounds_list):
    n = len(rounds_list[0]["longs"]) if rounds_list and rounds_list[0]["longs"] else 0
    return [sum(x["longs"][i][1] for x in rounds_list) / len(rounds_list) for i in range(n)]


def pct_loss(old_v, new_v):
    return 100.0 * (1.0 - new_v / old_v) if old_v else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True); ap.add_argument("--new", required=True)
    ap.add_argument("--prompts", required=True, help="directory of *.txt prompts (sorted by name)")
    ap.add_argument("--long-prompt", action="append", default=[], help="file with a long prompt (repeatable; decodes 128 tokens)")
    ap.add_argument("--arm", action="append", default=[], help="'name|tqserve args'")
    ap.add_argument("--rounds", type=int, default=1); ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-long-loss", type=float, default=8.0, help="percent the long-prompt decode may lose (one sample: noisier)")
    ap.add_argument("--max-loss", type=float, default=3.0, help="allowed decode loss, percent")
    ap.add_argument("--thinking", action="store_true", help="compare thinking mode (reasoning_content + content) byte-for-byte")
    ap.add_argument("--thinking-max-tokens", type=int, default=4096)
    ap.add_argument("--thinking-temp", type=float, default=0.6)
    ap.add_argument("--sampling", action="store_true", help="compare seeded sampling (temperature > 0) byte-for-byte")
    ap.add_argument("--sampling-temp", type=float, default=1.0)
    ap.add_argument("--sampling-top-p", type=float, default=0.95)
    ap.add_argument("--sampling-top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tools-check", action="store_true", help="compare structured tool_calls byte-for-byte")
    ap.add_argument("--tools-file", help="optional JSON list of {'messages': ..., 'tools': ...} tool-calling cases")
    ap.add_argument("--np-check", type=int, default=0); ap.add_argument("--np-args", default="", help="tqserve args for the np check")
    ap.add_argument("--port", type=int, default=18797); ap.add_argument("--out", default="rc_gate")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(f for f in os.listdir(a.prompts) if f.endswith(".txt"))
    prompts = [open(os.path.join(a.prompts, f), encoding="utf-8").read() for f in files]
    long_prompts = [open(lp, encoding="utf-8").read() for lp in a.long_prompt]
    tool_cases = None
    if a.tools_check:
        tool_cases = json.load(open(a.tools_file, encoding="utf-8")) if a.tools_file else DEFAULT_TOOL_CASES
    ok = True

    def say(line):
        print(line, flush=True); open(os.path.join(a.out, "rc_gate.result"), "a").write(line + "\n")

    for arm in a.arm:
        name, args = arm.split("|", 1)
        res = {"old": [], "new": []}
        for r in range(a.rounds):
            for which in ("old", "new"):
                tag = "%s_%s_r%d" % (name.replace(" ", "_"), which, r + 1)
                res[which].append(run_arm(
                    getattr(a, which), args, a.port, prompts, long_prompts, a.max_tokens,
                    os.path.join(a.out, tag + ".log"),
                    thinking=a.thinking, thinking_max_tokens=a.thinking_max_tokens, thinking_temp=a.thinking_temp,
                    sampling=a.sampling, sampling_temp=a.sampling_temp, sampling_top_p=a.sampling_top_p,
                    sampling_top_k=a.sampling_top_k, seed=a.seed, tool_cases=tool_cases,
                    check_sampling_repeat=(which == "new" and r == 0),
                ))
        mean = {w: mean_speed(res[w], "speeds") for w in res}
        lmeans = {w: per_long_speeds(res[w]) for w in res}
        tmean = {w: mean_speed(res[w], "thinking_speeds") for w in res}
        smean = {w: mean_speed(res[w], "sampling_speeds") for w in res}
        same = all(o == n for o, n in zip(res["old"][0]["texts"], res["new"][0]["texts"]))
        lsame = all(o[0] == n[0] for o, n in zip(res["old"][0]["longs"], res["new"][0]["longs"]))
        tsame = (not a.thinking) or (res["old"][0]["thinking"] == res["new"][0]["thinking"])
        ssame = (not a.sampling) or (res["old"][0]["sampling"] == res["new"][0]["sampling"] and
                                     all(x["sampling_repeat_ok"] for x in res["new"]))
        tools_same = (not a.tools_check) or (res["old"][0]["tools"] == res["new"][0]["tools"])
        loss = pct_loss(mean["old"], mean["new"])
        llosses = [pct_loss(o, n) for o, n in zip(lmeans["old"], lmeans["new"])]
        lloss = max(llosses) if llosses else 0.0
        tloss = pct_loss(tmean["old"], tmean["new"]) if a.thinking else 0.0
        sloss = pct_loss(smean["old"], smean["new"]) if a.sampling else 0.0
        good = verdict(same, lsame, loss, lloss, a.max_loss, a.max_long_loss,
                       thinking_same=tsame, thinking_loss=tloss,
                       sampling_same=ssame, sampling_loss=sloss,
                       tools_same=tools_same, long_losses=llosses)
        ok &= good
        if len(long_prompts) == 1:
            long_str = "  long old %.1f new %.1f (%+.1f %%)" % (lmeans["old"][0], lmeans["new"][0], -llosses[0])
        elif len(long_prompts) > 1:
            long_str = "  " + " ".join(
                "long[%d] old %.1f new %.1f (%+.1f %%)" % (i, o, n, -ll)
                for i, (o, n, ll) in enumerate(zip(lmeans["old"], lmeans["new"], llosses))
            )
        else:
            long_str = ""
        extra = ""
        if a.thinking:
            extra += "  think %.1f->%.1f (%+.1f %%, %s)" % (tmean["old"], tmean["new"], -tloss, "same" if tsame else "DIFFERS")
        if a.sampling:
            extra += "  samp %.1f->%.1f (%+.1f %%, %s)" % (smean["old"], smean["new"], -sloss, "same" if ssame else "DIFFERS")
        if a.tools_check:
            extra += "  tools %s" % ("same" if tools_same else "DIFFERS")
        say("%-24s chat old %.1f new %.1f tok/s (%+.1f %%)%s%s | text %s%s | %s" % (
            name, mean["old"], mean["new"], -loss, long_str,
            extra, "identical" if same else "DIFFERS", "" if lsame else ", long DIFFERS", "PASS" if good else "FAIL"))
    if a.np_check > 1:
        n = a.np_check
        if len(prompts) < n: sys.exit("np check needs %d prompts" % n)
        s = Server(a.new, a.np_args + " --np 1", a.port, os.path.join(a.out, "np1.log"))
        try: alone = [request(a.port, t, a.max_tokens)[0] for t in prompts[:n]]
        finally: s.stop()
        for k in sorted({2, 4, n} & set(range(2, n + 1))):
            s = Server(a.new, a.np_args + " --np %d" % k, a.port, os.path.join(a.out, "np%d.log" % k))
            try:
                with concurrent.futures.ThreadPoolExecutor(k) as ex: got = list(ex.map(lambda t: request(a.port, t, a.max_tokens)[0], prompts[:k]))
            finally: s.stop()
            exact = sum(g == x for g, x in zip(got, alone[:k])); distinct = len({hashlib.md5(g.encode()).hexdigest() for g in got})
            good = exact == k and distinct == k; ok &= good
            say("np %d: %d / %d == np 1, %d / %d distinct | %s" % (k, exact, k, distinct, k, "PASS" if good else "FAIL"))
    say("RC_GATE %s" % ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
