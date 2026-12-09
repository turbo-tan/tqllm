#!/usr/bin/env python3
"""Local web helper for tqChat: read_link and web_search over HTTP on 127.0.0.1.

    python3 tools/serve/webtools.py [--port 8088]

tqserve has no HTTPS client, so tqChat asks this helper to fetch pages. It listens on loopback only,
answers only loopback browser origins, fetches public web addresses only (checked again on every
redirect), and reads one page per call (no JavaScript is run, so script-rendered pages come back thin).
POST /read_link   {"url": "https://..."}                   -> {"url","title","text","truncated"}
POST /web_search  {"query": "...", "max_results": 5}       -> {"results":[{"title","url","snippet"}]}
web_search asks the SearXNG instance named by TQ_WEBTOOLS_SEARXNG (its JSON output must be enabled), so the query goes only
to the search engine you chose; read_link sends only the requested URL.
"""
import argparse
import html.parser
import http.client
import http.server
import ipaddress
import json
import os
import re
import socket
import ssl
import urllib.parse
import urllib.request

MAX_BYTES = 2 * 1024 * 1024
MAX_TEXT = 12000
MAX_REDIRECTS = 4
TIMEOUT = 8
UA = "Mozilla/5.0 (compatible; tqchat-webtools/1.0)"
SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form", "template"}
BREAK_TAGS = {"p", "div", "li", "br", "tr", "h1", "h2", "h3", "h4", "h5", "section", "article", "pre", "blockquote"}
TEXT_TYPES = ("text/", "application/xhtml+xml", "application/json", "application/xml")
LOOPBACK_ORIGIN = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$", re.I)


def allow_loopback():
    return os.environ.get("TQ_WEBTOOLS_ALLOW_LOOPBACK") == "1"


class PageText(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title, self.parts, self.skip, self.in_title = [], [], 0, False

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self.skip += 1
        elif tag == "title":
            self.in_title = True
        elif tag in BREAK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self.skip:
            self.skip -= 1
        elif tag == "title":
            self.in_title = False
        elif tag in BREAK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.in_title:
            self.title.append(data)
        elif not self.skip:
            self.parts.append(data)


def page_text(markup):
    parser = PageText()
    parser.feed(markup)
    text = re.sub(r"[ \t\r\f\v]+", " ", "".join(parser.parts))
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return re.sub(r"\s+", " ", "".join(parser.title)).strip(), text


def resolve(url):
    """Validate a URL and return (scheme, host, port, ip, path_and_query); raise ValueError if it is not public."""
    parts = urllib.parse.urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Only http and https links are supported")
    if parts.username or parts.password:
        raise ValueError("Links with credentials are not supported")
    host = parts.hostname.lower().rstrip(".")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".lan")):
        if not allow_loopback():
            raise ValueError("Private network links are not supported")
    try:
        addresses = [str(ipaddress.ip_address(host))]
    except ValueError:
        try:
            addresses = list(dict.fromkeys(r[4][0].split("%", 1)[0] for r in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)))
        except OSError as exc:
            raise ValueError("Could not resolve the link host") from exc
    if not addresses:
        raise ValueError("Could not resolve the link host")
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if allow_loopback():
            if not ip.is_loopback:
                raise ValueError("Test mode is limited to loopback hosts")
        elif not ip.is_global:
            raise ValueError("Private network links are not supported")
    target = urllib.parse.urlunsplit(("", "", parts.path or "/", parts.query, ""))
    return parts.scheme, host, port, addresses[0], target


def connect(scheme, host, port, ip):
    sock = socket.create_connection((ip, port), timeout=TIMEOUT)
    if scheme == "https":
        sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
    conn = http.client.HTTPConnection(host, port, timeout=TIMEOUT)
    conn.sock = sock
    return conn


def fetch(url):
    """GET a public page. Returns (final_url, content_type, charset, bytes)."""
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        scheme, host, port, ip, target = resolve(current)
        conn = connect(scheme, host, port, ip)
        try:
            conn.request("GET", target, headers={"Host": host if port in (80, 443) else "%s:%d" % (host, port), "User-Agent": UA,
                                                  "Accept": "text/html,text/plain;q=0.9,*/*;q=0.5", "Accept-Encoding": "identity"})
            resp = conn.getresponse()
            if resp.status in (301, 302, 303, 307, 308):
                location = resp.getheader("Location")
                if not location:
                    raise ValueError("Redirect without a location")
                current = urllib.parse.urljoin(current, location)
                continue
            if resp.status >= 400:
                raise ValueError("The page answered HTTP %d" % resp.status)
            ctype = (resp.getheader("Content-Type") or "text/plain").split(";")[0].strip().lower()
            if not ctype.startswith(TEXT_TYPES):
                raise ValueError("Unsupported content type: " + ctype)
            charset = resp.msg.get_content_charset() or "utf-8"
            body = bytearray()
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                body.extend(chunk)
                if len(body) > MAX_BYTES:
                    raise ValueError("The page is larger than 2 MiB")
            return current, ctype, charset, bytes(body)
        finally:
            conn.close()
    raise ValueError("Too many redirects")


def read_link(url):
    final, ctype, charset, data = fetch(url)
    try:
        markup = data.decode(charset, errors="replace")
    except LookupError:
        markup = data.decode("utf-8", errors="replace")
    if ctype in ("text/html", "application/xhtml+xml"):
        title, text = page_text(markup)
    else:
        title, text = "", markup.strip()
    return {"url": final, "title": title, "text": text[:MAX_TEXT], "truncated": len(text) > MAX_TEXT}


def web_search(query, max_results=5):
    base = os.environ.get("TQ_WEBTOOLS_SEARXNG", "").strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise ValueError("web_search needs a search engine: start the helper with TQ_WEBTOOLS_SEARXNG=https://your-searxng-host")
    query = str(query).strip()[:300]
    if not query:
        raise ValueError("Empty query")
    req = urllib.request.Request(base + "/search?" + urllib.parse.urlencode({"q": query, "format": "json"}), headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        data = json.loads(resp.read(MAX_BYTES))
    out = [{"title": str(r.get("title", "")).strip(), "url": r.get("url", ""), "snippet": re.sub(r"\s+", " ", str(r.get("content", ""))).strip()}
           for r in data.get("results", []) if str(r.get("url", "")).startswith("http")]
    if not out:
        raise ValueError("The search engine returned no results")
    return {"query": query, "results": out[:max(1, min(int(max_results or 5), 10))]}


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "tqchat-webtools"

    def log_message(self, fmt, *args):
        pass

    def trusted(self):
        host = (self.headers.get("Host") or "").split(":")[0].lower()
        return self.client_address[0] in ("127.0.0.1", "::1") and host in ("127.0.0.1", "localhost", "[::1]")

    def send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        origin = self.headers.get("Origin") or ""
        if LOOPBACK_ORIGIN.match(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        if not self.trusted() or not LOOPBACK_ORIGIN.match(self.headers.get("Origin") or ""):
            return self.send(403, {"error": "forbidden"})
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", self.headers["Origin"])
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Vary", "Origin")
        self.end_headers()

    def do_GET(self):
        if not self.trusted():
            return self.send(403, {"error": "forbidden"})
        if self.path == "/health":
            return self.send(200, {"ok": True, "tools": ["read_link", "web_search"]})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if not self.trusted():
            return self.send(403, {"error": "forbidden"})
        origin = self.headers.get("Origin")
        if origin and not LOOPBACK_ORIGIN.match(origin):
            return self.send(403, {"error": "forbidden origin"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 16384:
                return self.send(413, {"error": "request too large"})
            args = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(args, dict):
                raise ValueError("Send a JSON object")
            if self.path == "/read_link":
                return self.send(200, read_link(str(args.get("url", ""))))
            if self.path == "/web_search":
                return self.send(200, web_search(args.get("query", ""), args.get("max_results", 5)))
            self.send(404, {"error": "not found"})
        except (ValueError, OSError, http.client.HTTPException) as exc:
            self.send(200, {"error": str(exc) or exc.__class__.__name__})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8088)
    args = ap.parse_args()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("tqchat web helper on http://127.0.0.1:%d (read_link, web_search)" % args.port, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
