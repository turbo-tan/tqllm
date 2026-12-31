"""Tests for python/tqllm/download.py: resumable download with a local HTTP server.

The server speaks like huggingface.co: the repo address answers HEAD with a 302 that carries X-Linked-Size and
X-Linked-ETag and points at a signed /cdn/ address; that address answers HEAD with 403 and no X-Linked header, and
serves GET with Range.
"""
import hashlib
import http.client
import http.server
import os
import sys
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from tqllm import download  # noqa: E402

DATA = bytes(range(100))
ETAG = '"abc123"'
SHA = '"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"'  # the sha256 of DATA'


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass

    def do_HEAD(self):
        self.route(head=True)

    def do_GET(self):
        self.route()

    def route(self, head=False):
        path = self.path
        self.server.seen.append((path, dict((k.lower(), v) for k, v in self.headers.items())))
        if path == "/repo/resolve/main/missing":
            self.send_response(404)
            self.end_headers()
        elif path == "/repo/resolve/main/sha":
            self.linked("/cdn/sha", self.server.etag or SHA)
        elif path == "/repo/resolve/main/renamed":  # a repo that was renamed: no X-Linked header, only a Location
            self.send_response(302)
            self.send_header("Location", "/repo/resolve/main/x")
            self.end_headers()
        elif path == "/repo/resolve/main/plain":  # a 302 with ETag and Content-Length but no X-Linked header
            self.send_response(302)
            self.send_header("Location", "/repo/resolve/main/x")
            self.send_header("ETag", '"zzz"')
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path == "/repo/resolve/main/loop":
            self.send_response(302)
            self.send_header("Location", "/repo/resolve/main/loop")
            self.end_headers()
        elif path == "/repo/resolve/main/nosize":
            self.send_response(302)
            self.send_header("Location", "/cdn/x")
            self.send_header("X-Linked-ETag", ETAG)
            self.end_headers()
        elif path == "/repo/resolve/main/flaky":  # the re-locate after the break answers 500 once
            if self.server.flaky == 1:
                self.server.flaky = 2
                self.send_response(500)
                self.end_headers()
            else:
                self.linked("/cdn/flaky")
        elif path.startswith("/repo/resolve/main/"):  # the file name may be in a sub folder: drafters/x.gguf
            self.linked("/cdn/" + path.rsplit("/", 1)[1])
        elif path == "/cdn/short":  # ends early without an error: 100 promised, 40 sent
            self.serve(DATA[:40], head)
        elif path == "/cdn/norange":
            self.serve(DATA, head, range_ok=False)
        elif path == "/cdn/wrong":  # a 206 that starts where we are not
            self.serve(DATA, head, start=1, end=len(DATA) - 1)
        elif path == "/cdn/once":  # 403 the first time, then the file
            if self.server.once:
                self.server.once = False
                self.send_response(403)
                self.end_headers()
                return
            self.serve(DATA, head)
        elif path == "/cdn/flaky":  # the first GET ends early, the second one serves the rest
            if self.server.flaky == 0:
                self.server.flaky = 1
                self.serve(DATA[:40], head)
            else:
                self.serve(DATA, head)
        elif path.startswith("/cdn/"):
            self.serve(DATA, head)
        else:
            self.send_response(404)
            self.end_headers()

    def linked(self, cdn, etag=None):
        self.send_response(302)
        self.send_header("Location", cdn)
        self.send_header("X-Linked-Size", str(len(DATA)))
        self.send_header("X-Linked-ETag", etag or self.server.etag or ETAG)
        self.end_headers()

    def serve(self, data, head, range_ok=True, start=None, end=None):
        rng = self.headers.get("Range")
        if range_ok and rng:
            start = start if start is not None else int(rng.split("=")[1].rstrip("-"))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end if end is not None else len(data) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            if not head:
                self.wfile.write(data[start:])
        else:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if not head:
                self.wfile.write(data)


class TestDownload(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.server.seen, self.server.etag, self.server.once = [], None, False
        self.server.flaky = 0
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True, kwargs={"poll_interval": 0.05}).start()
        os.environ["HF_ENDPOINT"] = f"http://127.0.0.1:{self.port}"
        os.environ.pop("HF_TOKEN", None)
        self.folder = Path(self.tmp.name) / "models"
        self.said = []
        patcher = unittest.mock.patch.object(download.time, "sleep")
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.server.shutdown()
        self.tmp.cleanup()
        os.environ.pop("HF_ENDPOINT", None)
        os.environ.pop("HF_TOKEN", None)

    def get(self, name="x", repo="repo", folder=None, etag=None):
        """Download; etag= names the part the file already has (None: the one the server gives)."""
        if etag:
            self.server.etag = etag
        try:
            return download.download(repo, name, folder or self.folder, say=self.said.append)
        finally:
            self.server.etag = None

    def part(self, name="x", etag="abc123", data=b""):
        p = self.folder / f"{name}.{etag}.part"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def requests(self, path=None):
        """The requests the server saw, as (path, headers); path=None takes every one."""
        return [(p, h) for p, h in self.server.seen if path is None or p == path]

    def header(self, path, key):
        """The value of key in the last request to path, or None."""
        seen = self.requests(path)
        return seen[-1][1].get(key) if seen else None

    # the file, in a sub folder, whole
    def test_whole_file_in_a_sub_folder(self):
        result = self.get("drafters/x.gguf")
        self.assertEqual(result, self.folder / "drafters" / "x.gguf")
        self.assertEqual(result.read_bytes(), DATA)
        self.assertFalse(list(self.folder.glob("*.part")))

    def test_progress_lines(self):
        self.get()  # a fresh download: no "going on" line, one last line
        self.assertEqual(len(self.said), 1)
        self.assertNotIn("going on", self.said[0])
        self.assertIn("of 0.0 GB", self.said[0])
        (self.folder / "x").unlink()  # the second get() must not find the finished file
        self.said = []
        self.part(data=DATA[:50])
        self.get()  # a continued one: the "going on" line and the last line
        self.assertEqual(len(self.said), 2)
        self.assertIn("going on at 0.0 of 0.0 GB", self.said[0])
        self.assertNotIn("going on", self.said[1])

    # it goes on from a part, and the server sees the Range
    def test_goes_on_from_a_part(self):
        self.part(data=DATA[:50])
        self.assertEqual(self.get().read_bytes(), DATA)
        self.assertEqual(self.header("/cdn/x", "range"), "bytes=50-")

    def test_cut_in_the_middle_twice(self):
        self.part(data=DATA[:30])
        self.assertEqual(self.get().read_bytes(), DATA)
        (self.folder / "x").unlink()  # the second get() must not find the finished file
        self.server.seen = []  # the second cut: the file is cut again and downloaded again
        self.part(data=DATA[:70])
        self.assertEqual(self.get().read_bytes(), DATA)
        self.assertEqual([h.get("range") for _, h in self.requests("/cdn/x")], ["bytes=70-"])
        self.assertEqual(self.header("/cdn/x", "range"), "bytes=70-")

    # the connection ends early without an error: read() gives b"" although bytes are missing
    def test_early_end_without_error(self):
        self.part("short", data=DATA[:40])
        with self.assertRaises(SystemExit) as cm:
            self.get("short")
        self.assertIn("broke 5 times", str(cm.exception))
        self.assertIn("it goes on at 0.0 of 0.0 GB", str(cm.exception))
        self.assertEqual(len(self.requests("/cdn/short")), 5)
        self.assertEqual((self.folder / "short.abc123.part").stat().st_size, 40)

    def test_server_without_range_starts_over(self):
        self.part("norange", data=DATA[:50])
        self.assertEqual(self.get("norange").read_bytes(), DATA)

    def test_wrong_start_in_content_range_is_not_written(self):
        self.part("wrong", data=b"y" * 50)
        with self.assertRaises(SystemExit) as cm:
            self.get("wrong")
        self.assertIn("broke 5 times", str(cm.exception))
        self.assertEqual((self.folder / "wrong.abc123.part").stat().st_size, 50)

    def test_damaged_file(self):
        self.part("sha", etag="e3b0c44298fc", data=DATA)
        with self.assertRaises(SystemExit) as cm:
            self.get("sha")
        self.assertEqual(str(cm.exception), "tqllm: sha arrived damaged and was deleted. Run the command again.")
        self.assertFalse((self.folder / "sha.e3b0c44298fc.part").exists())

    def test_right_sha256_passes_and_leaves_no_part(self):
        self.server.etag = '"' + hashlib.sha256(DATA).hexdigest() + '"'
        result = self.get("sha")
        self.assertEqual(result.read_bytes(), DATA)
        self.assertFalse(list(self.folder.glob("*.part")))

    def test_other_etag(self):
        self.part(data=DATA[:50])
        self.assertEqual(self.get("x", etag="zzz999").read_bytes(), DATA)  # a part of another etag is not used
        self.assertFalse((self.folder / "x.zzz999.part").exists())  # and it is a leftover of this file

    def test_404_names_the_file(self):
        with self.assertRaises(SystemExit) as cm:
            self.get("missing")
        self.assertIn("missing", str(cm.exception))

    def test_redirect_etag_and_size_do_not_count(self):
        self.assertEqual(self.get("plain").read_bytes(), DATA)
        self.assertEqual([p for p, _ in self.requests()],
                         ["/repo/resolve/main/plain", "/repo/resolve/main/x", "/cdn/x"])

    def test_no_internet_at_the_start(self):
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        os.environ["HF_ENDPOINT"] = f"http://127.0.0.1:{port}"
        with self.assertRaises(SystemExit) as cm:
            self.get()
        self.assertIn("can not be reached", str(cm.exception))
        self.assertIn(f"127.0.0.1:{port}", str(cm.exception))

    def test_403_from_the_cdn_once_then_a_new_address(self):
        self.server.once = True
        self.assertEqual(self.get("once").read_bytes(), DATA)
        self.assertEqual([p for p, _ in self.requests()], ["/repo/resolve/main/once", "/cdn/once", "/repo/resolve/main/once", "/cdn/once"])

    def test_head_500_after_a_break_counts_as_a_try(self):
        self.assertEqual(self.get("flaky").read_bytes(), DATA)
        self.assertEqual([p for p, _ in self.requests()],
                         ["/repo/resolve/main/flaky", "/cdn/flaky", "/repo/resolve/main/flaky", "/cdn/flaky"])

    def test_token_never_at_the_cdn(self):
        os.environ["HF_TOKEN"] = "test-token"
        self.get()
        self.assertEqual(self.header("/repo/resolve/main/x", "authorization"), "Bearer test-token")
        self.assertIsNone(self.header("/cdn/x", "authorization"))

    def test_second_download_at_the_same_time(self):
        import fcntl
        with open(self.part(data=b""), "ab") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(SystemExit) as cm:
                self.get()
            self.assertIn("another tqllm", str(cm.exception))

    def test_finished_file_needs_no_network(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "x").write_bytes(DATA)
        self.server.seen = []
        self.assertEqual(self.get().read_bytes(), DATA)
        self.assertEqual(self.server.seen, [])

    def test_leftovers_are_deleted_and_others_stay(self):
        cache = self.folder / ".cache" / "huggingface" / "download"
        cache.mkdir(parents=True)
        (self.folder / "drafters" / ".cache" / "huggingface" / "download").mkdir(parents=True)
        mine = [self.part(data=b""), cache / "a.abc123.1.incomplete"]
        stay = [self.part("y", data=b""), self.folder / "drafters" / "x.gguf.abc123.part",
                self.folder / "drafters" / ".cache" / "huggingface" / "download" / "b.zzz999.1.incomplete"]
        for p in mine + stay:
            p.write_bytes(b"z")
        self.get()
        for p in mine:
            self.assertFalse(p.exists(), p)
        for p in stay:
            self.assertTrue(p.exists(), p)


if __name__ == "__main__":
    unittest.main()
