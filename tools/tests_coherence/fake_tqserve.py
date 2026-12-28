#!/usr/bin/env python3
"""Stand-in for tqserve in the coherence-gate and rc-gate tests: --port N --host H.

FAKE_MODE:
  good | garbage | wrong_needle | die_on_longdoc | no_health | bad_concurrency
  bad_thinking | loop_reasoning | empty_reasoning | terse_reasoning | garbage_reasoning
  nondet_sampling | garbage_sampling | ignore_seed
  bad_tool_name | bad_tool_json | bad_tool_followup | wrong_deep_mid
  diff_reasoning | diff_sampling | diff_tools | diff_long2 | slow_long2
  assert_cache_prompt_false | forbid_default_reasoning_effort
"""
import json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[sys.argv.index("--port") + 1])
mode = os.environ.get("FAKE_MODE", "good")
ctx_val = int(os.environ.get("FAKE_CONTEXT", "32768"))
tps_val = float(os.environ.get("FAKE_TPS", "100.0"))
_lock = threading.Lock()
_counter = 0

GOOD = {
    "capital of France": "Paris",
    "17 * 23": "391",
    "primary colours": "Red, yellow and blue.",
    "sentence about the sea": "The sea rolls under a grey sky and breaks softly on the shore.",
    "access code": "7319",
    "capital of Japan": "Tokyo",
    "12 * 12": "144",
    "Red Planet": "Mars",
    "formula of water": "H2O",
    "train departs at 09:15": "The train arrives at 14:40.",
    "Bulletins A, B, and C": "A: 4821, B: 9164, C: 3572.",
}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/health":
            payload = json.dumps({"status": "ok", "context": ctx_val}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        global _counter
        with _lock:
            _counter += 1
            call_idx = _counter
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = req.get("messages") or []
        last_msg = msgs[-1] if msgs else {}
        q = (msgs[0].get("content") or "") if msgs else ""
        temp = float(req.get("temperature") or 0.0)
        seed = req.get("seed")
        tools = req.get("tools")
        thinking = bool((req.get("chat_template_kwargs") or {}).get("enable_thinking"))

        finish_reason = "stop"
        msg = {}

        if mode == "garbage":
            msg["content"] = "sRi s?@%@@@@ question question question question question 333"
        elif tools and last_msg.get("role") == "tool":
            if mode == "bad_tool_followup":
                msg["content"] = "It is 5 degrees in Paris."
            else:
                msg["content"] = "The current weather in Lyon is 18 degrees Celsius and sunny."
        elif tools:
            finish_reason = "tool_calls"
            msg["content"] = None
            if "currency" in q.lower() or "eur" in q.lower():
                args = '{"amount": 42, "from_currency": "EUR", "to_currency": "USD"}'
                if mode == "diff_tools":
                    args = '{"amount": 43, "from_currency": "EUR", "to_currency": "USD"}'
                msg["tool_calls"] = [{"id": "call_0", "type": "function",
                                      "function": {"name": "convert_currency", "arguments": args}}]
            else:
                fn_name = "convert_currency" if mode == "bad_tool_name" else "get_weather"
                fn_args = "{city: Lyon" if mode == "bad_tool_json" else '{"city": "Lyon", "unit": "celsius"}'
                if mode == "diff_tools":
                    fn_args = '{"city": "Marseille", "unit": "celsius"}'
                msg["tool_calls"] = [{"id": "call_0", "type": "function",
                                      "function": {"name": fn_name, "arguments": fn_args}}]
        elif thinking:
            if mode == "bad_thinking":
                msg["reasoning_content"] = "09:15 plus 3 hours is 12:15, plus 25 minutes is 12:40."
                msg["content"] = "The train arrives at 13:40."
            elif mode == "loop_reasoning":
                msg["reasoning_content"] = "check the next step " * 6
                msg["content"] = "The train arrives at 14:40."
            elif mode == "empty_reasoning":
                msg["content"] = "The train arrives at 14:40."
            elif mode == "terse_reasoning":
                msg["reasoning_content"] = "09:15 + 3h = 12:15; 12:15 + 25m = 12:40; 12:40 + 2h = 14:40."
                msg["content"] = "The train arrives at 14:40."
            elif mode == "garbage_reasoning":
                msg["reasoning_content"] = "!!!@@@###$$$%%%^^^&&&***===+++"
                msg["content"] = "The train arrives at 14:40."
            elif mode == "diff_reasoning":
                msg["reasoning_content"] = f"Altered thought path for seed {seed} on prompt {q[:20]}."
                msg["content"] = next((v for k, v in GOOD.items() if k in q), f"Answer for {q[:24]}.")
            else:
                msg["reasoning_content"] = f"Step one adds three hours then twenty five minutes then two hours (seed {seed})."
                msg["content"] = next((v for k, v in GOOD.items() if k in q), f"Answer for {q[:24]}.")
        elif temp > 0.0:
            if mode == "assert_cache_prompt_false" and req.get("cache_prompt") is not False:
                msg["content"] = f"MISSING cache_prompt=false (got {req.get('cache_prompt')!r})"
            elif mode == "garbage_sampling":
                msg["content"] = "@@@ 111 %%% ### loop loop loop loop loop"
            elif mode == "ignore_seed":
                msg["content"] = "A quiet mountain lake reflects the pale morning sky with steady calm."
            elif mode == "nondet_sampling":
                msg["content"] = f"The quiet mountain lake glows softly under the early morning mist on call {call_idx}."
            elif mode == "diff_sampling":
                msg["content"] = f"A different sampled sentence for seed {seed} about the quiet mountain lake at dawn."
            else:
                msg["content"] = f"A quiet mountain lake reflects the pink dawn sky calmly for seed {seed}."
        else:
            a = next((v for k, v in GOOD.items() if k in q), f"Reply to {q[:32]}")
            if mode == "forbid_default_reasoning_effort" and "reasoning_effort" in req:
                a = f"UNEXPECTED reasoning_effort={req['reasoning_effort']!r}"
            elif mode == "wrong_needle" and "access code" in q:
                a = "1234"
            elif mode == "die_on_longdoc" and "access code" in q:
                os._exit(1)
            elif mode == "bad_concurrency" and "capital of Japan" in q:
                a = "Paris"
            elif mode == "wrong_deep_mid" and "Bulletins A, B, and C" in q:
                a = "A: 4821, B: 0000, C: 3572."
            elif mode == "diff_long2" and "LONG_PROMPT_TWO" in q:
                a = "Altered reply to second long prompt."
            msg["content"] = a

        pred_tps = tps_val
        if mode == "slow_long2":
            if "LONG_PROMPT_ONE" in q:
                pred_tps = tps_val * 1.25  # +25 % on long[0]
            elif "LONG_PROMPT_TWO" in q:
                pred_tps = tps_val * 0.85  # -15 % on long[1] (average is +5 %, yet long[1] collapsed)
        body = json.dumps({
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "timings": {"predicted_per_second": pred_tps, "prompt_ms": 10.0},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


if mode == "no_health":
    time.sleep(1)
    sys.exit(2)
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
