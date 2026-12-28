"""Browser gate for tqChat (chat, multi-round tool loop, config, compare, html/svg preview) against test-monitor.

python tests/test_chat_ui.py --binary build-cpu/test-monitor --output /tmp/tqchat-art
"""
import argparse
import faulthandler
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def html_preview_doc(port):
    js_url = f'http://127.0.0.1:{port}/three-mock.js'
    return (
        'Here is a widget:\n\n```html\n<!doctype html><html><head><title>Demo</title>'
        f'<script src="{js_url}"></script></head>'
        '<body><div id="pvOut">init</div><div id="pvIso">none</div><div id="pvThree">none</div>'
        '<script>document.getElementById("pvOut").textContent="ran";'
        'var sc = new THREE.Scene();'
        'document.getElementById("pvThree").textContent="THREE:"+THREE.REVISION+":"+sc.ok;'
        'try{var x=window.parent.localStorage.getItem("tqllm.tqchat.v1");document.getElementById("pvIso").textContent="leaked:"+x;}'
        'catch(e){document.getElementById("pvIso").textContent="blocked";}</script>'
        '</body></html>\n```'
    )


RAW_DOC_HEAD = '<!doctype html><html><head><title>Raw Page</title></head>\n<body>\n'
RAW_DOC_TAIL = '<p id="raw">raw</p>\n</body></html>'
CUT_HTML = '<!doctype html><html><head><title>Cut Page</title></head>\n<body>\n<p>half'
CUT_REPLY = 'Partial:\n\n```html\n' + CUT_HTML


def fenced_block(doc):
    return doc.split('```html\n', 1)[1].rsplit('\n```', 1)[0]


class ChatFixture(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/three-mock.js':
            payload = b"window.THREE = { REVISION: '160', Scene: function(){ this.ok = true; } };\n"
            self.send_response(200)
            self.send_header('Content-Type', 'application/javascript')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert self.path == '/v1/chat/completions'
        assert self.headers.get('Authorization') == ('Bearer ' + self.server.key if self.server.key else None)
        self.server.requests.append(body)
        msgs = body['messages']
        last = msgs[-1]
        prompt = last.get('content', '') if isinstance(last.get('content'), str) else ''

        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()

        def emit(val):
            data = ('data: ' + json.dumps(val, ensure_ascii=False) + '\n\n').encode('utf-8')
            self.wfile.write(data)
            self.wfile.flush()

        if last.get('role') == 'tool':
            tool_contents = [m['content'] for m in msgs if m.get('role') == 'tool']
            joined = ' '.join(tool_contents)
            assert '60' in joined and '"ok":true' in joined.replace(' ', ''), tool_contents
            emit({'choices': [{'delta': {'content': 'Loop verified: 60.'}}]})
            emit({'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                  'usage': {'prompt_tokens': 40, 'completion_tokens': 6},
                  'timings': {'predicted_per_second': 98.5}})
        elif prompt == 'loop calc todo':
            emit({'choices': [{'delta': {'tool_calls': [
                {'index': 0, 'id': 'call_calc_1', 'type': 'function', 'function': {'name': 'calc', 'arguments': '{"expression":'}},
                {'index': 1, 'id': 'call_todo_1', 'type': 'function', 'function': {'name': 'todo', 'arguments': '{"action":"set","items":[{"title":"Verify math","status":"done"}]}'}}
            ]}}]})
            emit({'choices': [{'delta': {'tool_calls': [
                {'index': 0, 'function': {'arguments': '"(12+8)*3"}'}}
            ]}}]})
            emit({'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}]})
        elif prompt == 'hello chat':
            emit({'choices': [{'delta': {'reasoning_content': 'fixture thought'}}]})
            emit({'choices': [{'delta': {'content': '<b>safe text</b> cafe\u00e9\n\n```python\nprint(1)\n```'}}]})
            emit({'choices': [{'delta': {}, 'finish_reason': 'stop'}], 'model': 'models/fixture-27B.gguf',
                  'usage': {'prompt_tokens': 131072, 'completion_tokens': 16},
                  'timings': {'prompt_n': 131072, 'prompt_ms': 420.0, 'prompt_per_second': 312076.2,
                              'predicted_n': 16, 'predicted_ms': 144.0, 'predicted_per_second': 111.2,
                              'draft_n': 20, 'draft_n_accepted': 16}})
        elif prompt == 'think stream':
            # held in two places so the waiting note and the live Thinking box are both seen in every browser
            self.server.think_wait.wait(20)
            emit({'choices': [{'delta': {'reasoning_content': 'Step one. '}}]})
            self.server.think_go.wait(20)
            emit({'choices': [{'delta': {'content': 'Answer: 42.'}}]})
            emit({'choices': [{'delta': {}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 9, 'completion_tokens': 5},
                  'timings': {'predicted_per_second': 90.0}})
        elif prompt == 'prefix followup':
            emit({'choices': [{'delta': {'content': 'Prefix preserved.'}}]})
            emit({'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                  'usage': {'prompt_tokens': 131092, 'completion_tokens': 4},
                  'timings': {'predicted_per_second': 115.0}})
        elif prompt == 'slow stream':
            import time
            try:
                emit({'choices': [{'delta': {'content': 'partial '}}]})
                for _ in range(40):
                    time.sleep(0.1)
                    emit({'choices': [{'delta': {'content': 'more '}}]})
            except (BrokenPipeError, ConnectionResetError):
                return
        elif prompt == 'compare prompt':
            sys_txt = msgs[0].get('content', '') if msgs[0].get('role') == 'system' else ''
            tag = 'Pane A reply' if 'concise' in sys_txt else 'Pane B reply'
            emit({'choices': [{'delta': {'content': tag}}]})
            emit({'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                  'usage': {'prompt_tokens': 16, 'completion_tokens': 4},
                  'timings': {'predicted_per_second': 85.0}})
        elif prompt == 'compare html':
            sys_txt = msgs[0].get('content', '') if msgs[0].get('role') == 'system' else ''
            html_body = ('```html\n<!doctype html><html><body><p id="ca">Pane A HTML</p></body></html>\n```'
                         if 'concise' in sys_txt
                         else '```html\n<!doctype html><html><body><p id="cb">Pane B HTML</p></body></html>\n```')
            emit({'choices': [{'delta': {'content': html_body}}]})
            emit({'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                  'usage': {'prompt_tokens': 18, 'completion_tokens': 8},
                  'timings': {'predicted_per_second': 88.0}})
        elif prompt == 'html preview':
            emit({'choices': [{'delta': {'content': html_preview_doc(self.server.server_port)}}]})
            emit({'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                  'usage': {'prompt_tokens': 20, 'completion_tokens': 12},
                  'timings': {'predicted_per_second': 95.0}})
        elif prompt == 'html stream':
            # the closing fence waits for the test, so the card is seen in its writing state in every browser
            emit({'choices': [{'delta': {'content': 'Writing it:\n\n```html\n<!doctype html><html><head><title>Slow Page</title></head>\n<body>\n'}}]})
            self.server.release.wait(20)
            emit({'choices': [{'delta': {'content': '<p>mid</p>\n'}}]})
            self.server.release2.wait(20)
            emit({'choices': [{'delta': {'content': '<p>done</p>\n</body></html>\n```\n\nAfter the file.'}}]})
            emit({'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                  'usage': {'prompt_tokens': 20, 'completion_tokens': 30},
                  'timings': {'predicted_per_second': 90.0}})
        elif prompt in ('html preview raw', 'html raw stream'):
            # a bare document with no fence, in two deltas; 'html raw stream' holds the second one for the test
            emit({'choices': [{'delta': {'content': RAW_DOC_HEAD}}]})
            if prompt == 'html raw stream':
                self.server.release_raw.wait(20)
            emit({'choices': [{'delta': {'content': RAW_DOC_TAIL}}]})
            emit({'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                  'usage': {'prompt_tokens': 20, 'completion_tokens': 14},
                  'timings': {'predicted_per_second': 93.0}})
        elif prompt == 'html cut':
            # max_tokens hit inside the block: the fence never closes
            emit({'choices': [{'delta': {'content': CUT_REPLY}}]})
            emit({'choices': [{'delta': {}, 'finish_reason': 'length'}],
                  'usage': {'prompt_tokens': 20, 'completion_tokens': 16},
                  'timings': {'predicted_per_second': 91.0}})
        elif prompt == 'html drop':
            # the connection drops inside the block: no finish_reason, no [DONE]
            emit({'choices': [{'delta': {'content': CUT_REPLY}}]})
            self.close_connection = True
            return
        elif prompt == 'svg preview':
            svg_doc = '```svg\n<svg viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg"><circle id="dot" cx="20" cy="20" r="15" fill="#38bdf8"/></svg>\n```'
            emit({'choices': [{'delta': {'content': svg_doc}}]})
            emit({'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                  'usage': {'prompt_tokens': 20, 'completion_tokens': 10},
                  'timings': {'predicted_per_second': 96.0}})
        else:
            emit({'choices': [{'delta': {'content': 'Config verified.'}}]})
            emit({'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                  'usage': {'prompt_tokens': 20, 'completion_tokens': 3},
                  'timings': {'predicted_per_second': 100.0}})
        self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()
        self.close_connection = True

    def log_message(self, *args):
        pass


def write_mode(path: Path, value: str) -> None:
    tmp = path.with_name(f'.{path.name}.tmp')
    tmp.write_text(value)
    os.replace(tmp, path)


def main():
    from playwright.sync_api import sync_playwright, expect
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    faulthandler.dump_traceback_later(480, exit=True)  # a hang (page.evaluate has no timeout) names its line
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory() as temporary, sync_playwright() as pw:
        mode = Path(temporary) / 'mode'
        for browser_name in ('chromium', 'firefox', 'webkit'):
            write_mode(mode, 'idle')
            upstream = ThreadingHTTPServer(('127.0.0.1', 0), ChatFixture)
            upstream.requests = []
            upstream.release = threading.Event()
            upstream.release_raw = threading.Event()
            upstream.release2 = threading.Event()
            upstream.think_wait = threading.Event()
            upstream.think_go = threading.Event()
            upstream.key = 'browser-test-key'
            upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
            upstream_thread.start()
            server = subprocess.Popen(
                [str(args.binary.resolve()), '--fixture', str(mode), 'browser-test-key', str(upstream.server_port)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            page = None
            try:
                port = int(server.stdout.readline().strip())
                browser = getattr(pw, browser_name).launch()
                page = browser.new_page(viewport={'width': 1440, 'height': 900}, reduced_motion='reduce')
                errors = []
                expecting_preview_error = [False]
                def on_page_error(e):
                    msg = str(e)
                    if expecting_preview_error[0] and 'boom preview' in msg:
                        return
                    # WebKit reports a snapshot poll cut off by the /chat <-> /monitor page switch as a page error;
                    # the page already catches it (pollSnapshot retries). Seen 1 in 9 local runs.
                    if browser_name == 'webkit' and 'due to access control checks' in msg and '/api/monitor/v1/snapshot' in msg:
                        return
                    errors.append(msg)
                page.on('pageerror', on_page_error)
                page.goto(f'http://127.0.0.1:{port}/chat')

                expect(page.locator('#authForm')).to_be_visible()
                expect(page.locator('#liveRateText')).to_have_text('Access required')
                page.locator('#apiKeyInput').fill('browser-test-key')
                page.locator('#authForm button[type="submit"]').click()
                expect(page.locator('#liveRateText')).to_contain_text('Connected')
                expect(page.locator('#authForm')).not_to_be_visible()
                assert 'browser-test-key' not in page.evaluate('JSON.stringify(localStorage)'), 'API key leaked to localStorage'

                assert page.locator('#addPersonBtn').count() == 0 and page.locator('#peopleDialog').count() == 0
                for ctrl in ('sidebarToggle', 'newChatBtn', 'configBtn', 'monitorLink', 'attachBtn', 'toolsToggleBtn', 'sendBtn', 'stopBtn', 'themeBtn', 'keyBtn'):
                    box = page.locator('#' + ctrl).bounding_box()
                    assert box and box['width'] >= 44 and box['height'] >= 44, (browser_name, ctrl, box)

                # 1:1 streaming + XSS safety + Thinking + Long-Context Run details + Code Copy
                page.locator('#chatPrompt').fill('hello chat')
                page.locator('#sendBtn').click()
                expect(page.locator('#chatStatus')).to_have_text('Done')
                first_msg = page.locator('#messageList .msg.assistant').first
                expect(first_msg.locator('.msg-body')).to_contain_text('<b>safe text</b>')
                assert first_msg.locator('.msg-body b').count() == 0, 'XSS: rendered <b> element'
                expect(first_msg.locator('details.thought-box pre')).to_have_text('fixture thought')
                expect(first_msg.locator('.code-block button.copy-code')).to_be_visible()
                expect(first_msg.locator('.msg-telemetry')).to_contain_text('131.1K in / 16 out')
                expect(first_msg.locator('.msg-telemetry')).to_contain_text('draft 80%')
                # status chip: model name as the server reported it + total time
                expect(first_msg.locator('.msg-telemetry .chip-model')).to_have_text('models/fixture-27B.gguf')
                expect(first_msg.locator('.msg-telemetry')).to_contain_text('111.2 tok/s')
                expect(first_msg.locator('.msg-telemetry')).to_contain_text(re.compile(r'total [0-9.]+ m?s'))
                assert first_msg.locator('.msg-telemetry').get_attribute('aria-label').startswith('Reply stats: models/fixture-27B.gguf')
                expect(first_msg.locator('details.thought-box summary')).to_have_text(re.compile(r'^Thought for [0-9.]+ s$'))

                # before the first token: a waiting note, not a bare cursor; then a live, open Thinking box;
                # once the answer starts the box folds to "Thought for N s"
                page.locator('#chatPrompt').fill('think stream')
                page.locator('#sendBtn').click()
                think_msg = page.locator('#messageList .msg.assistant').last
                expect(think_msg.locator('.msg-body')).to_have_class(re.compile(r'\bawaiting\b'))
                assert 'Waiting for the model' in think_msg.locator('.msg-body').evaluate(
                    "e => getComputedStyle(e, '::before').content"), 'waiting note missing'
                upstream.think_wait.set()
                expect(think_msg.locator('details.thought-box summary')).to_have_text('Thinking...')
                expect(think_msg.locator('details.thought-box')).to_have_attribute('open', '')
                expect(think_msg.locator('details.thought-box pre')).to_have_text('Step one.')
                assert think_msg.locator('.msg-body').evaluate(
                    "e => getComputedStyle(e, '::before').content") in ('none', 'normal'), 'waiting note shown while thinking'
                upstream.think_go.set()
                expect(page.locator('#chatStatus')).to_have_text('Done')
                think_msg = page.locator('#messageList .msg.assistant').last
                expect(think_msg.locator('details.thought-box summary')).to_have_text(re.compile(r'^Thought for [0-9.]+ s$'))
                assert think_msg.locator('details.thought-box').get_attribute('open') is None, 'thinking box should fold after the answer'
                expect(think_msg.locator('.msg-body')).not_to_have_class(re.compile(r'\bawaiting\b'))
                first_msg.get_by_role('button', name='Run details').click()
                expect(page.locator('#runDetails')).to_be_visible()
                expect(page.locator('#detailSpeed')).to_contain_text('111.2 tok/s')
                expect(page.locator('#detailTokens')).to_contain_text('131,072 (131.1K) / 16')
                expect(page.locator('#detailDraft')).to_contain_text('80.0% (16/20)')
                page.locator('#closeDetailsBtn').click()
                expect(page.locator('#runDetails')).not_to_be_visible()

                # Prefix-cache / Inkling2 turn-reuse check: Turn 2 messages[0..1] byte-identical to Turn 1
                page.locator('#chatPrompt').fill('prefix followup')
                page.locator('#sendBtn').click()
                expect(page.locator('#messageList')).to_contain_text('Prefix preserved.')
                req1, req2 = upstream.requests[-2], upstream.requests[-1]
                assert json.dumps(req2['messages'][:2]) == json.dumps(req1['messages'][:2]), (req1['messages'], req2['messages'])
                assert json.dumps(req2['messages'][2]) == json.dumps({'role': 'assistant', 'content': '<b>safe text</b> cafe\u00e9\n\n```python\nprint(1)\n```'}), req2['messages']

                # Mid-stream Stop / AbortController check
                page.locator('#chatPrompt').fill('slow stream')
                page.locator('#sendBtn').click()
                expect(page.locator('#messageList')).to_contain_text('partial')
                page.locator('#stopBtn').click()
                expect(page.locator('#chatStatus')).to_have_text('Stopped')
                expect(page.locator('#sendBtn')).to_be_enabled()

                # Multi-round tool loop (calc + todo -> final reply)
                page.locator('#chatPrompt').fill('loop calc todo')
                page.locator('#sendBtn').click()
                expect(page.locator('#messageList')).to_contain_text('Loop verified: 60.')
                expect(page.locator('#todoPanel')).to_be_visible()
                expect(page.locator('#todoList')).to_contain_text('Verify math')
                expect(page.locator('details.tool-step').first).to_contain_text('Round 1/6')

                # Config dialog (Generation + Tools & Loop + Memory)
                page.locator('#configBtn').click()
                expect(page.locator('#configDialog')).to_be_visible()
                page.locator('#cfgSystemPrompt').fill('Custom sys prompt')
                page.locator('#cfgTemp').fill('0.45')
                page.locator('#cfgTopP').fill('0.9')
                page.locator('#cfgMaxTokens').fill('256')
                page.locator('#cfgSeed').fill('42')
                page.get_by_role('tab', name='Tools & Loop').click()
                page.locator('.tool-chk[data-tool="calc"]').uncheck()
                page.get_by_role('tab', name='Memory').click()
                page.locator('#memoryAddInput').fill('Prefers concise tables')
                page.locator('#memoryAddBtn').click()
                expect(page.locator('#memoryList')).to_contain_text('Prefers concise tables')
                page.locator('#doneConfigBtn').click()
                expect(page.locator('#configDialog')).not_to_be_visible()

                page.locator('#newChatBtn').click()
                page.locator('#chatPrompt').fill('config check')
                page.locator('#sendBtn').click()
                expect(page.locator('#messageList')).to_contain_text('Config verified.')
                sent = upstream.requests[-1]
                assert sent['temperature'] == 0.45, sent
                assert sent['top_p'] == 0.9, sent
                assert sent['max_tokens'] == 256, sent
                assert sent['seed'] == 42, sent
                assert 'Custom sys prompt' in sent['messages'][0]['content'], sent
                tool_names = [t['function']['name'] for t in sent.get('tools', [])]
                assert 'calc' not in tool_names and 'todo' in tool_names, tool_names

                # Compare two replies + HTML side-by-side preview
                page.locator('#newChatBtn').click()
                page.locator('#starterCompareBtn').click()
                expect(page.locator('#compareView')).to_be_visible()
                page.locator('#chatPrompt').fill('compare prompt')
                page.locator('#sendBtn').click()
                expect(page.locator('#outA')).to_contain_text('Pane A reply')
                expect(page.locator('#outB')).to_contain_text('Pane B reply')
                page.locator('#chatPrompt').fill('compare html')
                page.locator('#sendBtn').click()
                expect(page.locator('#outA')).to_contain_text('Pane A HTML')
                expect(page.locator('#outB')).to_contain_text('Pane B HTML')
                page.locator('#comparePreviewBtn').click()
                expect(page.locator('#comparePreviewGrid')).to_be_visible()
                expect(page.frame_locator('#compareFrameA').locator('#ca')).to_have_text('Pane A HTML')
                expect(page.frame_locator('#compareFrameB').locator('#cb')).to_have_text('Pane B HTML')
                page.locator('#exitCompareBtn').click()

                # HTML & SVG sandboxed srcdoc preview + error bridge + Source edit revision + mobile 390px
                page.locator('#newChatBtn').click()
                page.locator('#chatPrompt').fill('html preview')
                page.locator('#sendBtn').click()
                # html file card (default ON): title, size / lines, code hidden, Play opens the preview
                card = page.locator('#messageList .msg.assistant').last.locator('.file-card')
                expect(card).to_be_visible()
                expect(card.locator('.file-card-title')).to_have_text('Demo')
                expect(card.locator('.file-card-sub')).to_contain_text(re.compile(r'^[0-9.]+ KB \. 1 line$'))
                card_code = page.locator('#messageList .msg.assistant').last.locator('.code-block')
                expect(card_code).to_be_hidden()
                expect(page.locator('#messageList .msg.assistant').last.locator('.msg-body')).to_contain_text('Here is a widget:')
                card.get_by_role('button', name='Play demo.html in preview').click()
                expect(page.locator('#previewPanel')).to_be_visible()
                expect(page.frame_locator('#previewFrame').locator('#pvOut')).to_have_text('ran')
                expect(page.frame_locator('#previewFrame').locator('#pvThree')).to_have_text('THREE:160:true')
                expect(page.frame_locator('#previewFrame').locator('#pvIso')).to_have_text('blocked')
                expect(page.locator('#previewError')).not_to_be_visible()

                # Source edit + Reload -> Revision 2 (source edit) + runtime error bridge
                page.locator('#previewSrcBtn').click()
                expect(page.locator('#previewCode')).to_be_visible()
                expecting_preview_error[0] = True
                edited_src = '<!doctype html><html><head><title>Edit</title></head><body><div id="pvOut">edited</div><script>setTimeout(function(){throw new Error("boom preview")},10);</script></body></html>'
                page.locator('#previewCode').fill(edited_src)
                page.locator('#previewReloadBtn').click()
                expect(page.frame_locator('#previewFrame').locator('#pvOut')).to_have_text('edited')
                expect(page.locator('#previewRevision option')).to_have_count(2)
                expect(page.locator('#previewRevision option').nth(1)).to_contain_text('(source edit)')
                expect(page.locator('#previewError')).to_be_visible()
                expect(page.locator('#previewError')).to_contain_text(re.compile(r'Preview error:.*(boom preview|Script error)'))
                expecting_preview_error[0] = False

                # Check mobile 390px overflow with preview open
                page.set_viewport_size({'width': 390, 'height': 844})
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'mobile preview overflow'
                chip0 = page.locator('#messageList .msg-telemetry').first
                expect(chip0).to_be_visible()
                assert chip0.evaluate('e => e.scrollWidth <= e.clientWidth + 1'), 'stats chip clipped at 390px'
                assert card.locator('button.file-play').bounding_box()['height'] >= 44, 'card button under 44px on mobile'
                page.set_viewport_size({'width': 1440, 'height': 900})
                page.locator('#previewCloseBtn').click()
                expect(page.locator('#previewPanel')).not_to_be_visible()
                assert page.locator('#previewFrame').get_attribute('srcdoc') == ''

                # Show code toggles the original code block; Download saves exactly the block as <title>.html
                show = card.locator('button.file-code')
                expect(show).to_have_attribute('aria-expanded', 'false')
                expect(show).to_have_attribute('aria-label', 'Show code of demo.html')
                show.click()
                expect(card_code).to_be_visible()
                expect(show).to_have_attribute('aria-expanded', 'true')
                expect(show).to_have_attribute('aria-label', 'Hide code of demo.html')
                expect(show).to_have_text('Hide code')
                expect(card_code.locator('pre code')).to_have_text(fenced_block(html_preview_doc(upstream.server_port)))
                show.click()
                expect(card_code).to_be_hidden()
                with page.expect_download() as dl_info:
                    card.locator('button.file-download').click()
                dl = dl_info.value
                assert dl.suggested_filename == 'demo.html', dl.suggested_filename
                saved = Path(dl.path()).read_text(encoding='utf-8')
                assert saved == fenced_block(html_preview_doc(upstream.server_port)), saved[:200]

                # Copy puts exactly the html block on the clipboard: the async clipboard API where it works, and on a
                # plain-http LAN page (no secure context, writeText missing or rejecting) the textarea fallback
                page.evaluate("""() => {
                  window.__copied = [];
                  Object.defineProperty(navigator, 'clipboard', {configurable: true,
                    value: {writeText: s => { window.__copied.push(['api', s]); return Promise.resolve(); }}});
                  const orig = document.execCommand.bind(document);
                  document.execCommand = c => { if (c === 'copy') { window.__copied.push(['fallback', document.activeElement.value]); return true; } return orig(c); };
                }""")
                copy_btn = card.locator('button.file-copy')
                expect(copy_btn).to_have_attribute('aria-label', 'Copy the html of demo.html')
                copy_btn.click()
                expect(copy_btn).to_have_text('Copied')
                page.evaluate("""() => { navigator.clipboard.writeText = () => Promise.reject(new Error('NotAllowedError')); }""")
                expect(copy_btn).to_have_text('Copy', timeout=3000)
                copy_btn.click()
                expect(copy_btn).to_have_text('Copied')
                copied = page.evaluate('window.__copied')
                want = fenced_block(html_preview_doc(upstream.server_port))
                if page.evaluate('window.isSecureContext'):
                    assert copied[0] == ['api', want], copied[0][1][:200]
                assert copied[-1] == ['fallback', want], copied[-1][1][:200]

                # the card is view only: the next request carries the original reply text
                page.locator('#chatPrompt').fill('card followup')
                page.locator('#sendBtn').click()
                expect(page.locator('#messageList')).to_contain_text('Config verified.')
                hist = [m for m in upstream.requests[-1]['messages'] if m['role'] == 'assistant']
                assert hist[-1]['content'] == html_preview_doc(upstream.server_port), hist[-1]

                # streaming: the card shows "writing..." with a line count and no Play until the fence closes
                page.locator('#chatPrompt').fill('html stream')
                page.locator('#sendBtn').click()
                s_msg = page.locator('#messageList .msg.assistant').last
                expect(s_msg.locator('.file-card.writing')).to_be_visible()
                expect(s_msg.locator('.file-card-sub')).to_have_text('writing... 2 lines')
                expect(s_msg.locator('.file-card-title')).to_have_text('Slow Page')
                assert s_msg.locator('.file-card button.file-play').count() == 0
                assert s_msg.locator('.file-card button.file-download').count() == 0
                # keyboard focus on Show code survives the re-render of the next delta
                s_msg.locator('.file-card button.file-code').focus()
                upstream.release.set()
                expect(s_msg.locator('.file-card-sub')).to_have_text('writing... 3 lines')
                assert page.evaluate("document.activeElement.classList.contains('file-code')"), 'focus lost on delta'
                upstream.release2.set()
                expect(page.locator('#chatStatus')).to_have_text('Done')
                expect(s_msg.locator('.file-card')).not_to_have_class(re.compile(r'writing'))
                expect(s_msg.locator('.file-card button.file-play')).to_be_visible()
                expect(s_msg.locator('.msg-body p').last).to_have_text('After the file.')
                # pin it by id: '.last' would move on to the replies sent below
                s_msg = page.locator('#messageList [data-msg-id="%s"]' % s_msg.get_attribute('data-msg-id'))

                # a bare document (no fence) streams as a card too: writing..., then Play once the reply ends
                page.locator('#chatPrompt').fill('html raw stream')
                page.locator('#sendBtn').click()
                r_msg = page.locator('#messageList .msg.assistant').last
                expect(r_msg.locator('.file-card.writing')).to_be_visible()
                expect(r_msg.locator('.file-card-title')).to_have_text('Raw Page')
                expect(r_msg.locator('.file-card-sub')).to_have_text('writing... 2 lines')
                assert r_msg.locator('.file-card button.file-play').count() == 0
                upstream.release_raw.set()
                expect(page.locator('#chatStatus')).to_have_text('Done')
                expect(r_msg.locator('.file-card')).not_to_have_class(re.compile(r'writing|incomplete'))
                expect(r_msg.locator('.file-card-sub')).to_contain_text(re.compile(r'^[0-9.]+ KB \. 4 lines$'))
                r_msg.locator('.file-card button.file-play').click()
                expect(page.frame_locator('#previewFrame').locator('#raw')).to_have_text('raw')
                page.locator('#previewCloseBtn').click()

                # max_tokens inside the block: the card says incomplete and the download is named partial
                page.locator('#chatPrompt').fill('html cut')
                page.locator('#sendBtn').click()
                expect(page.locator('#chatStatus')).to_have_text('Done')
                c_msg = page.locator('#messageList .msg.assistant').last
                expect(c_msg.locator('.file-card.incomplete')).to_be_visible()
                expect(c_msg.locator('.file-card-sub')).to_contain_text(re.compile(r'^incomplete \. [0-9.]+ KB \. 3 lines$'))
                expect(c_msg.locator('.file-card button.file-download')).to_have_text('Download partial')
                with page.expect_download() as dl_info:
                    c_msg.locator('.file-card button.file-download').click()
                assert Path(dl_info.value.path()).read_text(encoding='utf-8') == CUT_HTML

                # lost connection inside the block: the stop note stays out of the file and shows below the card
                page.locator('#chatPrompt').fill('html drop')
                page.locator('#sendBtn').click()
                expect(page.locator('#chatStatus')).to_contain_text('Error')
                d_msg = page.locator('#messageList .msg.assistant').last
                expect(d_msg.locator('.file-card.incomplete')).to_be_visible()
                d_msg = page.locator('#messageList [data-msg-id="%s"]' % d_msg.get_attribute('data-msg-id'))
                expect(d_msg.locator('.msg-body p').last).to_contain_text('[Stopped early:')
                d_msg.locator('.file-card button.file-code').click()
                expect(d_msg.locator('.code-block pre code')).to_have_text(CUT_HTML)
                with page.expect_download() as dl_info:
                    d_msg.locator('.file-card button.file-download').click()
                assert Path(dl_info.value.path()).read_text(encoding='utf-8') == CUT_HTML

                # setting OFF restores the raw code block with its Preview button; ON again for the rest
                page.locator('#configBtn').click()
                page.locator('#cfgHtmlFileCard').uncheck()
                page.locator('#doneConfigBtn').click()
                assert page.locator('#messageList .file-card').count() == 0
                expect(s_msg.locator('.code-block')).to_be_visible()
                expect(s_msg.locator('.code-block button.preview-code-btn')).to_be_visible()
                assert json.loads(page.evaluate('localStorage.getItem("tqllm.tqchat.v1")'))['config']['display'] == {'htmlFileCard': False}
                page.locator('#chatPrompt').fill('html preview raw')
                page.locator('#sendBtn').click()
                expect(page.locator('#chatStatus')).to_have_text('Done')
                raw_msg = page.locator('#messageList .msg.assistant').last
                assert raw_msg.locator('.file-card').count() == 0
                expect(raw_msg.locator('.code-block button.preview-code-btn')).to_be_visible()
                # OFF: the dropped-connection note stays where the text put it, exactly as before the card
                expect(d_msg.locator('.code-block pre code')).to_contain_text('[Stopped early:')
                page.locator('#configBtn').click()
                page.locator('#cfgHtmlFileCard').check()
                page.locator('#doneConfigBtn').click()
                expect(raw_msg.locator('.file-card')).to_be_visible()
                expect(raw_msg.locator('.file-card-title')).to_have_text('Raw Page')

                # SVG preview
                page.locator('#chatPrompt').fill('svg preview')
                page.locator('#sendBtn').click()
                expect(page.locator('.code-block button.preview-code-btn').last).to_be_visible()
                page.locator('.code-block button.preview-code-btn').last.click()
                expect(page.locator('#previewTitle')).to_have_text('SVG preview')
                expect(page.frame_locator('#previewFrame').locator('svg #dot')).to_be_visible()
                page.locator('#previewCloseBtn').click()

                # Light/Dark toggle and desktop/mobile overflow checks
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'desktop overflow'
                page.locator('#themeBtn').click()
                assert page.evaluate('document.documentElement.dataset.theme') == 'light'
                page.locator('#themeBtn').click()
                page.set_viewport_size({'width': 390, 'height': 844})
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'mobile overflow'
                page.screenshot(path=str(args.output / f'tqchat-{browser_name}-mobile.png'), full_page=True)
                # Header /monitor <-> /chat pill switch
                page.set_viewport_size({'width': 1440, 'height': 900})
                page.locator('#monitorLink').click()
                expect(page.locator('#chatInput')).to_be_visible()
                expect(page.locator('#chartLine')).to_be_attached()
                page.locator('#chatLink').click()
                expect(page.locator('#chatPrompt')).to_be_visible()
                assert 'browser-test-key' not in page.evaluate('JSON.stringify(localStorage)'), 'API key persisted'
                assert not errors, errors
                results.append({'browser': browser_name, 'passed': True, 'page_errors': errors})
                browser.close()
            except Exception:
                if page is not None and not page.is_closed():
                    page.screenshot(path=str(args.output / f'tqchat-{browser_name}-failure.png'), full_page=True)
                raise
            finally:
                if server.poll() is None:
                    server.terminate()
                    server.wait(timeout=5)
                upstream.shutdown()
                upstream.server_close()
                upstream_thread.join(timeout=5)
    (args.output / 'chat-results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results))


if __name__ == '__main__':
    main()
