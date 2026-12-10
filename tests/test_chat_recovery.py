#!/usr/bin/env python3
"""tqChat connection recovery, in a real browser against a mock model server (no GPU, no tqserve binary).

Serves tools/serve/chat.html and a fake /v1/chat/completions that can drop the connection before any token,
cut the stream in the middle, or answer normally. Needs: python3 -m pip install playwright; playwright install chromium.
Run: python3 tests/test_chat_recovery.py
"""
import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import os
PAGE = Path(os.environ.get('TQCHAT_HTML') or (Path(__file__).resolve().parent.parent / 'tools' / 'serve' / 'chat.html')).read_bytes()
STATE = {'mode': 'ok', 'calls': 0}


def chunk(text, finish=None):
    d = {'choices': [{'delta': {'content': text} if text else {}, 'finish_reason': finish}]}
    return ('data: ' + json.dumps(d) + '\n\n').encode()


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ('/', '/index.html', '/chat'):
            self.send_response(200); self.send_header('Content-Type', 'text/html'); self.end_headers(); self.wfile.write(PAGE)
        elif self.path.startswith('/v1/models'):
            body = json.dumps({'data': [{'id': 'mock'}]}).encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length') or 0))
        if not self.path.startswith('/v1/chat/completions'):
            self.send_response(404); self.end_headers(); return
        STATE['calls'] += 1
        mode = STATE['mode']
        if mode == 'drop_first' and STATE['calls'] == 1:
            self.connection.shutdown(socket.SHUT_RDWR)  # no response at all
            return
        self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
        if mode == 'cut':
            self.wfile.write(chunk('The first half of the answer'))
            self.wfile.flush()
            return  # connection closes without [DONE] or a finish reason
        self.wfile.write(chunk('Hello from the mock'))
        self.wfile.write(chunk('', 'stop'))
        self.wfile.write(b'data: [DONE]\n\n')


def main():
    from playwright.sync_api import sync_playwright
    srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = 'http://127.0.0.1:%d/' % srv.server_port
    failures = []

    def check(name, cond, detail=''):
        print(('PASS ' if cond else 'FAIL ') + name + (' - ' + detail if detail and not cond else ''))
        if not cond:
            failures.append(name)

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for mode in ('ok', 'drop_first', 'cut'):
            STATE.update(mode=mode, calls=0)
            page = browser.new_page()
            page.goto(url)
            page.fill('#prompt', 'hi') if page.query_selector('#prompt') else page.fill('textarea', 'hi')
            page.keyboard.press('Enter')
            page.wait_for_function("() => !document.querySelector('.streaming-cursor')", timeout=15000)
            page.wait_for_timeout(300)
            text = page.inner_text('#messageList')
            if mode == 'ok':
                check('normal answer shown', 'Hello from the mock' in text, text[-200:])
                check('normal answer is one request', STATE['calls'] == 1, str(STATE['calls']))
            elif mode == 'drop_first':
                check('dropped-before-first-token is retried once and answered', 'Hello from the mock' in text, text[-200:])
                check('retry made exactly two requests', STATE['calls'] == 2, str(STATE['calls']))
            else:
                check('cut stream keeps the partial text', 'The first half of the answer' in text, text[-200:])
                check('cut stream says it stopped early', 'Stopped early' in text, text[-200:])
                check('cut stream is not retried', STATE['calls'] == 1, str(STATE['calls']))
            page.close()
        browser.close()
    srv.shutdown()
    print('FAILED: ' + ', '.join(failures) if failures else 'all passed')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
