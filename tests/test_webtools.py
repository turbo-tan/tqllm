"""tqChat web helper: page text extraction, public-only fetching, loopback-only origins."""
import http.server
import importlib.util
import json
import os
import threading
import unittest
import urllib.request
from pathlib import Path

spec = importlib.util.spec_from_file_location("webtools", Path(__file__).resolve().parents[1] / "tools" / "serve" / "webtools.py")
webtools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(webtools)

PAGE = (b"<!doctype html><title> Kernel  notes </title><nav>menu links</nav><script>var x=1</script>"
        b"<h1>Prefill</h1><p>Reached 2347 tokens per second.</p><footer>footer text</footer>")


class Pages(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/redir":
            self.send_response(302)
            self.send_header("Location", "http://10.1.2.3/secret")
            self.end_headers()
        elif self.path == "/bin":
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            self.wfile.write(b"\x00\x01")
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(PAGE)


class WebToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Pages)
        threading.Thread(target=cls.pages.serve_forever, daemon=True).start()
        cls.base = "http://127.0.0.1:%d" % cls.pages.server_address[1]
        cls.helper = http.server.ThreadingHTTPServer(("127.0.0.1", 0), webtools.Handler)
        threading.Thread(target=cls.helper.serve_forever, daemon=True).start()
        cls.hurl = "http://127.0.0.1:%d" % cls.helper.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.pages.shutdown()
        cls.helper.shutdown()

    def setUp(self):
        os.environ.pop("TQ_WEBTOOLS_ALLOW_LOOPBACK", None)

    def tearDown(self):
        os.environ.pop("TQ_WEBTOOLS_ALLOW_LOOPBACK", None)

    def test_text_extraction_drops_chrome_and_scripts(self):
        title, text = webtools.page_text(PAGE.decode())
        self.assertEqual(title, "Kernel notes")
        self.assertIn("Reached 2347 tokens per second.", text)
        for dropped in ("menu links", "var x", "footer text"):
            self.assertNotIn(dropped, text)

    def test_private_and_non_web_targets_are_refused(self):
        for url in ("http://127.0.0.1/", "http://localhost:8080/", "http://10.0.0.5/", "http://%s/" % ".".join(("192", "168", "1", "1")),
                    "http://169.254.169.254/latest/meta-data", "http://[::1]/", "http://100.64.0.1/",
                    "file:///etc/passwd", "ftp://example.com/x", "http://user:pw@example.com/", "http://printer.lan/"):
            with self.assertRaises(ValueError, msg=url):
                webtools.resolve(url)

    def test_loopback_is_reachable_only_in_test_mode_and_redirects_are_rechecked(self):
        os.environ["TQ_WEBTOOLS_ALLOW_LOOPBACK"] = "1"
        out = webtools.read_link(self.base + "/page")
        self.assertEqual(out["title"], "Kernel notes")
        self.assertFalse(out["truncated"])
        with self.assertRaisesRegex(ValueError, "Test mode is limited"):
            webtools.read_link(self.base + "/redir")
        with self.assertRaisesRegex(ValueError, "Unsupported content type"):
            webtools.read_link(self.base + "/bin")

    def post(self, path, body, origin=None):
        headers = {"Content-Type": "application/json"}
        if origin:
            headers["Origin"] = origin
        req = urllib.request.Request(self.hurl + path, json.dumps(body).encode(), headers)
        return urllib.request.urlopen(req, timeout=10)

    def test_http_helper_answers_loopback_origins_only(self):
        os.environ["TQ_WEBTOOLS_ALLOW_LOOPBACK"] = "1"
        resp = self.post("/read_link", {"url": self.base + "/page"}, "http://127.0.0.1:8080")
        self.assertEqual(resp.headers["Access-Control-Allow-Origin"], "http://127.0.0.1:8080")
        self.assertEqual(json.load(resp)["title"], "Kernel notes")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/read_link", {"url": self.base + "/page"}, "https://evil.example")
        self.assertEqual(ctx.exception.code, 403)
        os.environ.pop("TQ_WEBTOOLS_ALLOW_LOOPBACK")
        refused = json.load(self.post("/read_link", {"url": "http://10.0.0.5/"}))
        self.assertIn("Private network", refused["error"])

    def test_search_needs_a_configured_engine_and_parses_json(self):
        os.environ.pop("TQ_WEBTOOLS_SEARXNG", None)
        with self.assertRaisesRegex(ValueError, "needs a search engine"):
            webtools.web_search("kernels")

        class Searx(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps({"results": [{"title": "A", "url": "https://example.com/a", "content": "short   snippet"},
                                               {"title": "bad", "url": "javascript:x"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Searx)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        os.environ["TQ_WEBTOOLS_SEARXNG"] = "http://127.0.0.1:%d" % srv.server_address[1]
        try:
            out = webtools.web_search("kernels", 5)
        finally:
            os.environ.pop("TQ_WEBTOOLS_SEARXNG", None)
            srv.shutdown()
        self.assertEqual(out["results"], [{"title": "A", "url": "https://example.com/a", "snippet": "short snippet"}])


if __name__ == "__main__":
    unittest.main()
