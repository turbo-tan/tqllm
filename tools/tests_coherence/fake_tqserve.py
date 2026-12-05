#!/usr/bin/env python3
"""Stand-in for tqserve in the coherence-gate tests: --port N --host H; FAKE_MODE = good | garbage | wrong_needle |
die_on_longdoc | no_health | bad_concurrency."""
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1]); mode = os.environ.get("FAKE_MODE", "good")
GOOD = {"capital of France": "Paris", "17 * 23": "391", "primary colours": "Red, yellow and blue.",
        "sentence about the sea": "The sea rolls under a grey sky and breaks softly on the shore.",
        "access code": "7319", "capital of Japan": "Tokyo", "12 * 12": "144", "Red Planet": "Mars", "formula of water": "H2O"}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404); self.end_headers(); self.wfile.write(b"{}")

    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][0]["content"]
        a = next((v for k, v in GOOD.items() if k in q), "?")
        if mode == "garbage":
            a = "sRi s?@%@@@@ question question question question question 333"
        elif mode == "wrong_needle" and "access code" in q:
            a = "1234"
        elif mode == "die_on_longdoc" and "access code" in q:
            os._exit(1)
        elif mode == "bad_concurrency" and "capital of Japan" in q:
            a = "Paris"
        body = json.dumps({"choices": [{"message": {"content": a}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)


if mode == "no_health":
    time.sleep(1); sys.exit(2)
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
