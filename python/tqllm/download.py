"""Resumable download from a Hugging Face repo (stdlib only)."""
import glob
import hashlib
import http.client
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None

CHUNK = 1 << 20
TIMEOUT = 30.0
TRIES = 5


def site():
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def _token():
    t = os.environ.get("HF_TOKEN")
    if t:
        return t.strip()
    try:
        return (Path.home() / ".cache" / "huggingface" / "token").read_text().strip()
    except OSError:
        return None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(url, headers=None, method="GET"):
    req = urllib.request.Request(url, headers=headers or {}, method=method)
    return urllib.request.build_opener(_NoRedirect()).open(req, timeout=TIMEOUT)


def _host(u):
    return urllib.parse.urlsplit(u).netloc


def locate(url, tok):
    """(size, etag, address) of a file: HEAD without following. The first answer carries X-Linked-Size and X-Linked-ETag
    and points at a signed address for GET only; a 3xx without X-Linked-ETag (a repo that was renamed) is followed on
    the same host, at most 5 times."""
    h = {"Authorization": "Bearer " + tok} if tok else {}
    for _ in range(TRIES):
        try:
            with _open(url, h, "HEAD") as r:
                return _size(r.headers), _etag(r.headers), url
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303, 307, 308):
                raise
            etag, size = _linked_etag(e.headers), _linked_size(e.headers)
            nxt = urllib.parse.urljoin(url, e.headers.get("Location", ""))
            if etag:
                return size, etag, nxt
            if not nxt or _host(nxt) != _host(url):
                raise
            url = nxt
    raise SystemExit(f"tqllm: {url}: no size or etag after {TRIES} redirects")


def _size(h):
    v = h.get("X-Linked-Size") or h.get("Content-Length")
    return int(v) if v and v.isdigit() else None


def _etag(h):
    v = (h.get("X-Linked-ETag") or h.get("ETag") or "").strip()
    return v[2:].strip().strip('"') if v.startswith("W/") else v.strip('"')


def _linked_size(h):
    v = h.get("X-Linked-Size")
    return int(v) if v and v.isdigit() else None


def _linked_etag(h):
    v = (h.get("X-Linked-ETag") or "").strip()
    return v[2:].strip().strip('"') if v.startswith("W/") else v.strip('"')


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def safe_name(name):
    """The name itself when it stays inside the models folder; else the program ends."""
    if not name or name[0] in "/~" or any(c in name for c in "\\:\0") or any(p in ("", ".", "..") for p in name.split("/")):
        raise SystemExit(f"tqllm: {name} is not a file name inside a repository.")
    return name


def _leftovers(folder, name, etag):
    """The half files of this file and of this etag: <name>.*.part beside it, and the .incomplete files of the
    huggingface cache that carry exactly this etag."""
    d = folder / Path(name).parent
    out = [p for p in d.glob(f"{glob.escape(Path(name).name)}.*.part") if p.is_file()]
    for c in (folder / ".cache" / "huggingface" / "download", d / ".cache" / "huggingface" / "download"):
        out += [p for p in c.glob(f"*.{glob.escape(etag)}.*.incomplete") if p.is_file()]
    return out


def download(repo, name, folder, say=print):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    safe_name(name)
    final = folder / name
    if final.exists():  # before any network
        return final
    url = f"{site()}/{repo}/resolve/main/{urllib.parse.quote(name)}"
    tok = _token()
    try:
        size, etag, addr = locate(url, tok)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"tqllm: {name}: server returned {e.code}") from e
    except (urllib.error.URLError, OSError) as e:
        raise SystemExit(f"tqllm: {_host(url)} can not be reached: check the internet connection.") from e
    if not size:
        raise SystemExit(f"tqllm: {name}: the server gave no size")

    def download_one_version(size, etag, addr):
        """Download one version of the file. Returns True when done, False when the file changed."""
        part = folder / f"{name}.{re.sub(r'[^a-zA-Z0-9]', '', etag)[:12]}.part"
        part.parent.mkdir(parents=True, exist_ok=True)
        f = open(part, "ab", buffering=0)
        if fcntl:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                raise SystemExit("another tqllm downloads this file already")
        have, tries = f.tell(), 0
        if have > size:
            f.truncate(0)
            have = 0
        start, t0, last = have, time.monotonic(), time.monotonic()

        def line():
            now = time.monotonic()
            rate = (have - start) / max(now - t0, 1e-6) / 2**20
            return f"  {have / 2**30:.1f} of {size / 2**30:.1f} GB  {rate:.0f} MB/s"

        if have:
            say(f"going on at {have / 2**30:.1f} of {size / 2**30:.1f} GB")
        try:
            while have < size:
                before = have
                try:
                    h = {"Authorization": "Bearer " + tok} if tok and addr == url else {}
                    if have:
                        h["Range"] = f"bytes={have}-"
                    with _open(addr, h) as r:
                        if r.status == 206:
                            m = re.search(r"bytes (\d+)-(\d+)/(\d+|\*)", r.headers.get("Content-Range", ""))
                            if not m:
                                raise OSError(f"{name}: Content-Range {r.headers.get('Content-Range')} malformed")
                            start_pos, end_pos, total = int(m.group(1)), int(m.group(2)), m.group(3)
                            if start_pos != have:
                                raise OSError(f"{name}: Content-Range starts at {start_pos}, expected {have}")
                            if total != "*" and int(total) != size:
                                return False  # file changed
                        elif have:
                            f.truncate(0)
                            have = 0
                        while have < size:
                            b = r.read(min(CHUNK, size - have))
                            if not b:  # the connection ended early without an error
                                raise OSError(f"{name}: the connection ended at {have} of {size}")
                            try:
                                view = memoryview(b)
                                while view:
                                    view = view[f.write(view):]
                            except OSError as e:
                                try:
                                    f.truncate(have)
                                except OSError:
                                    pass
                                raise SystemExit(f"tqllm: could not write to {name}: {e.strerror}") from e
                            have += len(b)
                            now = time.monotonic()
                            if now - last >= 10:
                                last = now
                                say(line())
                except (OSError, http.client.HTTPException):
                    pass
                tries = 0 if have > before else tries + 1
                if tries == TRIES:
                    raise SystemExit(f"tqllm: the connection to {_host(url)} broke {TRIES} times. "
                                     f"Run the command again: it goes on at {have / 2**30:.1f} of {size / 2**30:.1f} GB.")
                if have < size:
                    time.sleep(2 ** tries)
                    try:
                        new_size, new_etag, addr = locate(url, tok)
                        if new_size != size or new_etag != etag:
                            return False  # file changed
                    except (OSError, http.client.HTTPException):
                        pass
            say(line())
            if os.fstat(f.fileno()).st_size != size:
                part.unlink(missing_ok=True)
                raise SystemExit(f"tqllm: {name} arrived damaged and was deleted. Run the command again.")
            if len(etag) == 64 and _sha256(part) != etag.lower():
                part.unlink(missing_ok=True)
                raise SystemExit(f"tqllm: {name} arrived damaged and was deleted. Run the command again.")
            os.replace(part, final)
        finally:
            f.close()
        return True

    # Try at most 3 times to download the file if it changes
    for attempt in range(3):
        if download_one_version(size, etag, addr):
            for p in _leftovers(folder, name, etag):
                p.unlink(missing_ok=True)
            return final

        # File changed: delete the old .part and re-locate
        old_part = folder / f"{name}.{re.sub(r'[^a-zA-Z0-9]', '', etag)[:12]}.part"
        old_part.unlink(missing_ok=True)
        try:
            size, etag, addr = locate(url, tok)
        except urllib.error.HTTPError as e:
            raise SystemExit(f"tqllm: {name}: server returned {e.code}") from e
        except (urllib.error.URLError, OSError) as e:
            raise SystemExit(f"tqllm: {_host(url)} can not be reached: check the internet connection.") from e

    raise SystemExit(f"tqllm: {name} changes on the site while it is being downloaded. Try again later.")
