#!/usr/bin/env python3
"""Pre-release coherence gate: no release answers garbage on a (model file, GPU) pair it lists as supported.

2.0.0: Qwen4-35B-A3B UD-IQ4_XS on a V100 produced garbage although the README listed it as supported; nobody had
run that (file, GPU) pair. This gate runs every row of a matrix file with the release tqserve and fails the release if
any answer is wrong or any reply looks like garbage. Every docs/SUPPORTED.md row must be a row here, on its GPU class.

Matrix file (one row per line, '#' comments):  NAME | ENV (or -) | tqserve args [| CHECKS]
    qwen4-ud-iq4xs | CUDA_VISIBLE_DEVICES=1 | --model /path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --context 16384 --qsa-from 4096

Basic checks per row (greedy, thinking off; default --suite basic), all must pass:
  capital  -> contains "Paris"            mult -> contains "391"
  colours  -> red, yellow and blue        sea  -> a plain sentence (letters >= 70 %, no token repeated 5 times in a row)
  longdoc  -> "7319" from a fact hidden at the start of an 8.6K-token document (needs >= 16384 tokens per slot)
  concurrency -> 4 different questions at once (the server's --np slots): each answer correct

Optional real-usage checks (--suite full, individual flags --thinking/--sampling/--tools/--deep, or 4th matrix column):
  thinking -> multi-step arithmetic with enable_thinking=True, temperature=0.6, seed=101: answer "14:40", no loops
  sampling -> temperature=1.0, top_p=0.95, top_k=20 with seeds 42/43/42 (cache_prompt=false): coherent replies,
              seed 43 != seed 42, and deterministic seed-42 repeat (a row may skip only the repeat via -sampling_seed)
  tools    -> structured tool_calls extraction (get_weather for Lyon) + follow-up role:"tool" turn citing 18 and Lyon
  deep     -> 3 needles at 10% / 50% / 90% of a long document sized from /health context and --qsa-from

Usage: tools/coherence_gate.py build/tqserve MATRIX (see tools/coherence_matrix.example.txt) [--only NAME] [--suite basic|full] [--port 18960]   exit 0 = every row PASS"""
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

EXTRA_CHECKS = ("thinking", "sampling", "tools", "deep")
CHECK_MODIFIERS = EXTRA_CHECKS + ("sampling_seed",)
DEFAULT_THINKING_MAX_TOKENS = 4096
LONGDOC_MAX_TOKENS = 200
DEEP_MAX_TOKENS = 128
DEEP_HEADROOM_TOKENS = 640  # DEEP_MAX_TOKENS + prompt wrapper, chat template, and filler-estimate slack
DEEP_MIN_TARGET_TOKENS = 4096
DEEP_FILLER_TOKENS = 33
DEEP_MIN_REPS = 90
DEEP_MIN_SLOT_CONTEXT = DEEP_MIN_REPS * DEEP_FILLER_TOKENS + DEEP_HEADROOM_TOKENS
THINKING_PROMPT = ("A train departs at 09:15, travels for 3 hours, stops for 25 minutes, and then travels for 2 more "
                   "hours. What time does it arrive? Give the final time in HH:MM format.")
SAMPLING_PROMPT = "Describe a quiet mountain lake at dawn in two sentences."
TOOLS_SCHEMA = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    }},
    {"type": "function", "function": {
        "name": "convert_currency",
        "description": "Convert an amount from one currency to another.",
        "parameters": {
            "type": "object",
            "properties": {
                "amount": {"type": "number"},
                "from_currency": {"type": "string"},
                "to_currency": {"type": "string"},
            },
            "required": ["amount", "from_currency", "to_currency"],
        },
    }},
]
TOOLS_PROMPT = "Use the available tool to check the current weather in Lyon in celsius."
DEEP_NEEDLES = (
    ("deep_start", "Bulletin A. The harbour beacon code is 4821. Record it accurately.", "4821"),
    ("deep_mid", "Bulletin B. The observatory vault code is 9164. Record it accurately.", "9164"),
    ("deep_end", "Bulletin C. The lighthouse relay code is 3572. Record it accurately.", "3572"),
)


def has_repeat_loop(text):
    toks = text.split()
    if any(toks[i] == toks[i + 1] == toks[i + 2] == toks[i + 3] == toks[i + 4] for i in range(len(toks) - 4)):
        return True
    # Detect 3 consecutive identical 4-token phrases (common thinking/sampling degeneration loop).
    for i in range(len(toks) - 11):
        if toks[i:i + 4] == toks[i + 4:i + 8] == toks[i + 8:i + 12]:
            return True
    return False


def letter_ratio(text):
    if not text:
        return 0.0
    alnum = sum(ch.isalnum() or ch.isspace() for ch in text)
    return alnum / len(text)


def plain(a):
    letters = sum(ch.isalpha() or ch.isspace() for ch in a)
    toks = a.split()
    rep = any(toks[i] == toks[i + 1] == toks[i + 2] == toks[i + 3] == toks[i + 4] for i in range(len(toks) - 4))
    return len(a) >= 15 and letters / max(1, len(a)) >= 0.7 and not rep


def ask_chat(url, messages, max_tokens=200, temperature=0, top_p=None, top_k=None, seed=None, thinking=False,
             tools=None, cache_prompt=None):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if thinking:
        body["chat_template_kwargs"] = {"enable_thinking": True}
    else:
        body["reasoning_effort"] = "off"
        body["chat_template_kwargs"] = {"enable_thinking": False}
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
    r = urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}), timeout=900)
    data = json.load(r)
    ch = data["choices"][0]
    msg = ch.get("message") or {}
    return {
        "content": (msg.get("content") or "").strip(),
        "reasoning_content": (msg.get("reasoning_content") or "").strip(),
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": ch.get("finish_reason") or "",
        "usage": data.get("usage") or {},
    }


def ask(url, q, max_tokens=200):
    return ask_chat(url, [{"role": "user", "content": q}], max_tokens=max_tokens)["content"]


def expand_args(args):
    """tqserve args from a matrix row: ~ and $VARS expanded in every token (a path after --model starts mid-string)."""
    return [os.path.expandvars(os.path.expanduser(t)) for t in shlex.split(args)]


def parse_flag_int(args_list, flag):
    val = 0
    prefix = flag + "="
    i = 0
    while i < len(args_list):
        tok = args_list[i]
        if tok == flag:
            if i + 1 < len(args_list):
                try:
                    val = int(args_list[i + 1])
                except ValueError:
                    val = 0
                i += 2
                continue
            val = 0
        elif tok.startswith(prefix):
            try:
                val = int(tok[len(prefix):])
            except ValueError:
                val = 0
        i += 1
    return val


def parse_checks_spec(spec, base_checks):
    """Parse optional 4th matrix column: '-', 'basic', 'full', or comma-separated checks (+name / -name).

    Supports excluding individual checks or subchecks (e.g. 'full,-sampling_seed' or '-sampling_seed' with --suite full).
    """
    if not spec or spec == "-":
        return tuple(base_checks)
    toks = [t.strip() for t in spec.split(",") if t.strip()]
    if not toks:
        return tuple(base_checks)
    all_mod = all(t[0] in "+-" for t in toks)
    out = list(base_checks) if all_mod else []
    skip_seed = "-sampling_seed" in out
    out = [c for c in out if c != "-sampling_seed"]
    for raw in toks:
        if raw == "basic":
            out = []
            skip_seed = False
            continue
        if raw in ("full", "+full"):
            for c in EXTRA_CHECKS:
                if c not in out:
                    out.append(c)
            skip_seed = False
            continue
        if raw.startswith("-"):
            name = raw[1:]
            if name == "sampling_seed":
                skip_seed = True
            elif name in EXTRA_CHECKS:
                out = [c for c in out if c != name]
            else:
                raise ValueError(f"unknown check {raw!r} (expected one of {CHECK_MODIFIERS}, 'basic', or 'full')")
            continue
        name = raw.lstrip("+")
        if name == "sampling_seed":
            skip_seed = False
            if "sampling" not in out:
                out.append("sampling")
        elif name in EXTRA_CHECKS:
            if name not in out:
                out.append(name)
        else:
            raise ValueError(f"unknown check {raw!r} (expected one of {CHECK_MODIFIERS}, 'basic', or 'full')")
    if skip_seed and "sampling" in out:
        out.append("-sampling_seed")
    return tuple(out)


def expected_check_names(checks):
    skip_seed = "-sampling_seed" in checks
    names = [qn for qn, _, _ in QS] + [qn for qn, _, _ in CONC]
    for c in checks:
        if c == "thinking":
            names.append("thinking")
        elif c == "sampling":
            names.append("sampling_quality")
            if not skip_seed:
                names.append("sampling_seed")
        elif c == "tools":
            names.extend(("tools_call", "tools_followup"))
        elif c == "deep":
            names.extend(k for k, _, _ in DEEP_NEEDLES)
    return names


def row_passed(res, checks=()):
    want = expected_check_names(checks)
    return ("error" not in res and len(res["checks"]) == len(want) and
            all(k in res["checks"] and res["checks"][k]["ok"] for k in want))


def slot_context(args_list, health):
    """Live per-slot context from /health, falling back to --context divided by --np unless --kv-unified / -kvu."""
    if isinstance(health, dict):
        try:
            health_ctx = int(health.get("context") or 0)
        except (TypeError, ValueError):
            health_ctx = 0
        if health_ctx > 0:
            return health_ctx
    ctx = parse_flag_int(args_list, "--context")
    np = parse_flag_int(args_list, "--np")
    if ctx > 0 and np > 1 and not ("--kv-unified" in args_list or "-kvu" in args_list):
        return ctx // np
    return ctx


def longdoc_context_error(prompt, health_ctx, max_tokens=LONGDOC_MAX_TOKENS):
    """Return a diagnostic message if longdoc cannot fit in the live slot context, else None."""
    if health_ctx <= 0:
        return None
    est_prompt = (len(prompt) + 5) // 6
    need = est_prompt + max_tokens
    if need > health_ctx:
        return (f"longdoc needs ~{est_prompt} prompt + {max_tokens} reply tok ({need}) "
                f"> slot context {health_ctx} (raise --context or lower --np)")
    return None


def compute_deep_target_tokens(args_list, health, deep_tokens="auto"):
    health_ctx = slot_context(args_list, health)
    if str(deep_tokens) != "auto":
        target = max(DEEP_MIN_REPS * DEEP_FILLER_TOKENS, int(deep_tokens))
        if health_ctx > 0 and target + DEEP_HEADROOM_TOKENS > health_ctx:
            raise ValueError(
                f"deep target {target} tok + {DEEP_HEADROOM_TOKENS} headroom exceeds "
                f"slot context {health_ctx} (raise --context or lower --np)"
            )
        return target
    qsa_from = parse_flag_int(args_list, "--qsa-from")
    if health_ctx >= 20480:
        return min(health_ctx - 2048, max(24576, qsa_from + 2048))
    if health_ctx > 0:
        if health_ctx < DEEP_MIN_SLOT_CONTEXT:
            raise ValueError(
                f"deep check needs slot context >= {DEEP_MIN_SLOT_CONTEXT} tok "
                f"(got {health_ctx}; raise --context or lower --np)"
            )
        return min(health_ctx - DEEP_HEADROOM_TOKENS, max(DEEP_MIN_TARGET_TOKENS, health_ctx - 2048))
    return 10240


def build_deep_prompt(target_tokens):
    # FILLER is ~33 tokens per copy; place 3 distinct needles at 10%, 50%, and 90%.
    reps = max(DEEP_MIN_REPS, int(target_tokens // DEEP_FILLER_TOKENS))
    i1 = max(1, reps // 10)
    i2 = max(i1 + 1, reps // 2)
    i3 = max(i2 + 1, (reps * 9) // 10)
    parts = [
        FILLER * i1, "\n", DEEP_NEEDLES[0][1], "\n",
        FILLER * (i2 - i1), "\n", DEEP_NEEDLES[1][1], "\n",
        FILLER * (i3 - i2), "\n", DEEP_NEEDLES[2][1], "\n",
        FILLER * max(1, reps - i3),
        "\nEnd of the long archive.\n\nQuestion: list the three numeric codes from Bulletins A, B, and C in order "
        "(A: harbour beacon code, B: observatory vault code, C: lighthouse relay code). Give only the three numbers.",
    ]
    return "".join(parts)


def run_thinking_check(url, require_reasoning=False, max_tokens=DEFAULT_THINKING_MAX_TOKENS):
    r = ask_chat(url, [{"role": "user", "content": THINKING_PROMPT}], max_tokens=max_tokens,
                 temperature=0.6, top_p=0.95, top_k=20, seed=101, thinking=True)
    content = r["content"]
    reasoning = r["reasoning_content"]
    reasoning_ok = (not reasoning) or (not has_repeat_loop(reasoning) and letter_ratio(reasoning) >= 0.55)
    need_ok = (not require_reasoning) or bool(reasoning)
    ok = ("14:40" in content and not has_repeat_loop(content) and
          r["finish_reason"] != "length" and reasoning_ok and need_ok)
    summary = f"content={content[:80]!r} reasoning_len={len(reasoning)} finish={r['finish_reason']}"
    return {"ok": bool(ok), "answer": summary[:160]}


def run_sampling_checks(url, check_seed=True):
    s1 = ask_chat(url, [{"role": "user", "content": SAMPLING_PROMPT}], max_tokens=160,
                  temperature=1.0, top_p=0.95, top_k=20, seed=42, thinking=False, cache_prompt=False)
    s3 = ask_chat(url, [{"role": "user", "content": SAMPLING_PROMPT}], max_tokens=160,
                  temperature=1.0, top_p=0.95, top_k=20, seed=43, thinking=False, cache_prompt=False)
    c1, c3 = s1["content"], s3["content"]
    diff_seed = bool(c1) and bool(c3) and c1 != c3
    qual_ok = plain(c1) and plain(c3) and not has_repeat_loop(c1) and not has_repeat_loop(c3) and diff_seed
    qual_ans = c1[:120] if diff_seed else f"same_for_seed_42_and_43={c1[:90]!r}"[:120]
    out = {"sampling_quality": {"ok": bool(qual_ok), "answer": qual_ans}}
    if check_seed:
        s2 = ask_chat(url, [{"role": "user", "content": SAMPLING_PROMPT}], max_tokens=160,
                      temperature=1.0, top_p=0.95, top_k=20, seed=42, thinking=False, cache_prompt=False)
        c2 = s2["content"]
        seed_ok = bool(c1) and c1 == c2
        out["sampling_seed"] = {"ok": bool(seed_ok), "answer": f"same={c1 == c2} s1={c1[:60]!r} s2={c2[:60]!r}"[:160]}
    return out


def run_tools_checks(url):
    r1 = ask_chat(url, [{"role": "user", "content": TOOLS_PROMPT}], max_tokens=256,
                  temperature=0, thinking=False, tools=TOOLS_SCHEMA)
    tcs = r1["tool_calls"]
    call_ok = False
    tc0 = None
    call_note = f"finish={r1['finish_reason']} calls={len(tcs)} content={r1['content'][:60]!r}"
    if r1["finish_reason"] == "tool_calls" and tcs:
        tc0 = tcs[0]
        fn = tc0.get("function") or {}
        name = fn.get("name") or ""
        raw_args = fn.get("arguments")
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception:
            parsed = None
        if isinstance(parsed, dict) and name == "get_weather":
            city_ok = "lyon" in str(parsed.get("city", "")).lower()
            unit_ok = ("unit" not in parsed) or ("c" in str(parsed.get("unit", "")).lower())
            call_ok = city_ok and unit_ok
        call_note = f"name={name} args={str(raw_args)[:80]}"
    out = {"tools_call": {"ok": bool(call_ok), "answer": call_note[:160]}}
    if not call_ok or tc0 is None:
        out["tools_followup"] = {"ok": False, "answer": "skipped: initial tool call invalid"}
        return out
    call_id = tc0.get("id") or "call_0"
    messages = [
        {"role": "user", "content": TOOLS_PROMPT},
        {"role": "assistant", "content": r1["content"] or None, "tool_calls": [tc0]},
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"city": "Lyon", "temp_c": 18, "condition": "sunny"})},
    ]
    r2 = ask_chat(url, messages, max_tokens=160, temperature=0, thinking=False, tools=TOOLS_SCHEMA)
    c2 = r2["content"]
    follow_ok = (r2["finish_reason"] != "tool_calls" and "18" in c2 and "lyon" in c2.lower() and not has_repeat_loop(c2))
    out["tools_followup"] = {"ok": bool(follow_ok), "answer": c2[:120]}
    return out


def run_deep_checks(url, args_list, health, deep_tokens="auto"):
    target = compute_deep_target_tokens(args_list, health, deep_tokens)
    prompt = build_deep_prompt(target)
    r = ask_chat(url, [{"role": "user", "content": prompt}], max_tokens=DEEP_MAX_TOKENS, temperature=0, thinking=False)
    ans = r["content"]
    out = {}
    for key, _, code in DEEP_NEEDLES:
        out[key] = {"ok": bool(code in ans and not has_repeat_loop(ans)),
                    "answer": f"target~{target}tok ans={ans[:100]!r}"[:160]}
    return out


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


def run_row(tq, name, env, args, port, log_dir, checks=(), deep_tokens="auto", require_reasoning=False,
            thinking_max_tokens=DEFAULT_THINKING_MAX_TOKENS):
    e = dict(os.environ)
    for kv in ([] if env in ("", "-") else env.split()):
        k, v = kv.split("=", 1); e[k] = v
    log_path = os.path.join(log_dir, f"{name}.log")
    log = open(log_path, "w")
    args_list = expand_args(args)
    cmd = [tq] + args_list + ["--host", "127.0.0.1", "--port", str(port)]
    p = subprocess.Popen(cmd, env=e, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    url, res = f"http://127.0.0.1:{port}", {"name": name, "checks": {}}
    health = {}
    try:
        for attempt in range(920):
            try:
                raw = urllib.request.urlopen(url + "/health", timeout=3).read()
                try:
                    health = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
                except Exception:
                    health = {}
                break
            except Exception:
                if p.poll() is not None:
                    log.flush(); res["error"] = f"server exited during load ({exit_reason(p, log_path)})"; return res
                time.sleep(0.1 if attempt < 20 else 2)
        else:
            res["error"] = "not healthy after 30 min"; return res
        if health:
            res["health"] = health
        slot_ctx = slot_context(args_list, health)
        for qn, q, ok in QS:
            if qn == "longdoc":
                ctx_err = longdoc_context_error(q, slot_ctx, LONGDOC_MAX_TOKENS)
                if ctx_err:
                    res["checks"][qn] = {"ok": False, "answer": f"ERROR {ctx_err}"[:120]}
                    continue
            try:
                a = ask(url, q, max_tokens=LONGDOC_MAX_TOKENS if qn == "longdoc" else 200)
                res["checks"][qn] = {"ok": bool(ok(a)), "answer": a[:120]}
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
        skip_seed = "-sampling_seed" in checks
        for chk in checks:
            if chk.startswith("-") or p.poll() is not None:
                continue
            try:
                if chk == "thinking":
                    res["checks"]["thinking"] = run_thinking_check(url, require_reasoning=require_reasoning,
                                                                   max_tokens=thinking_max_tokens)
                elif chk == "sampling":
                    res["checks"].update(run_sampling_checks(url, check_seed=not skip_seed))
                elif chk == "tools":
                    res["checks"].update(run_tools_checks(url))
                elif chk == "deep":
                    res["checks"].update(run_deep_checks(url, args_list, health, deep_tokens=deep_tokens))
            except Exception as ex:
                sub = (chk, "-sampling_seed") if (chk == "sampling" and skip_seed) else (chk,)
                for k in expected_check_names(sub):
                    if k not in res["checks"]:
                        res["checks"][k] = {"ok": False, "answer": f"ERROR {ex}"[:120]}
            if p.poll() is not None:
                log.flush(); res["error"] = f"server died during {chk} ({exit_reason(p, log_path)})"; break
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


def parse_matrix_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = [x.strip() for x in line.split("|", 3)]
            if len(parts) == 3:
                parts.append("")
            rows.append(tuple(parts))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tqserve"); ap.add_argument("matrix"); ap.add_argument("--only"); ap.add_argument("--port", type=int, default=18960)
    ap.add_argument("--out", default=os.path.expanduser("~/work/coherence-gate"))
    ap.add_argument("--suite", choices=("basic", "full"), default="basic", help="basic (default) or full (+thinking, sampling, tools, deep)")
    ap.add_argument("--thinking", action="store_true", help="enable thinking / reasoning check")
    ap.add_argument("--sampling", action="store_true", help="enable real sampling + seed repeatability checks")
    ap.add_argument("--tools", action="store_true", help="enable structured tool_calls + tool-return check")
    ap.add_argument("--deep", action="store_true", help="enable multi-depth long-context needles check")
    ap.add_argument("--deep-tokens", default="auto", help="target prompt tokens for deep needles ('auto' or integer)")
    ap.add_argument("--thinking-max-tokens", type=int, default=DEFAULT_THINKING_MAX_TOKENS,
                    help="max_tokens for the thinking check (default 4096)")
    ap.add_argument("--no-sampling-seed", action="store_true",
                    help="skip the same-seed repeatability subcheck (still checks sampling quality and seed 43 != seed 42)")
    ap.add_argument("--require-reasoning", action="store_true", help="require non-empty reasoning_content in thinking check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base_checks = list(EXTRA_CHECKS) if a.suite == "full" else []
    for c in EXTRA_CHECKS:
        if getattr(a, c) and c not in base_checks:
            base_checks.append(c)
    if a.no_sampling_seed and "sampling" in base_checks:
        base_checks.append("-sampling_seed")
    rows = parse_matrix_rows(a.matrix)
    results = []
    for name, env, args, spec in rows:
        if a.only and name != a.only:
            continue
        row_checks = parse_checks_spec(spec, base_checks)
        r = run_row(a.tqserve, name, env, args, a.port, a.out, checks=row_checks,
                    deep_tokens=a.deep_tokens, require_reasoning=a.require_reasoning,
                    thinking_max_tokens=a.thinking_max_tokens)
        r["pass"] = row_passed(r, row_checks)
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
