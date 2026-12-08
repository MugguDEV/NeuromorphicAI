"""Local IMX636 viewer. Only files under the adjacent data directory are served as frames."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
import threading
import io
import json
import webbrowser

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FILES = sorted(DATA.rglob("*.hdf5"))


class Clip:
    def __init__(self, path):
        self.file = h5py.File(path, "r", rdcc_nbytes=64 << 20)
        self.events = self.file["CD/events"]
        self.origin = int(self.events[0]["t"])
        self.duration = int(self.events[-1]["t"]) - self.origin + 1
        self.chunk = self.events.chunks[0] if self.events.chunks else 16384
        self.ends = {}

    def lower(self, t):
        # Binary search chunk boundaries, then search timestamps inside one chunk.
        d, n = self.events, self.chunk
        lo, hi = 0, (len(d) + n - 1) // n
        while lo < hi:
            mid = (lo + hi) // 2
            if mid not in self.ends:
                self.ends[mid] = int(d[min(len(d), (mid+1)*n)-1]["t"])
            if self.ends[mid] < t:
                lo = mid + 1
            else:
                hi = mid
        start = min(lo*n, len(d))
        return start + int(np.searchsorted(d[start:start+n]["t"], t))

    def frame(self, start, width):
        a = self.lower(self.origin + start)
        b = self.lower(self.origin + min(start + width, self.duration))
        pixels = np.zeros((720, 1280), dtype=np.uint8)
        for i in range(a, b, 500000):
            e = self.events[i:min(i+500000, b)]
            for p in (0, 1):
                mask = e["p"] == p
                pixels[e["y"][mask], e["x"][mask]] |= 1 << p
        im = Image.fromarray(pixels)
        im.putpalette([11,18,30, 255,144,83, 52,224,211, 240,245,255])
        buf = io.BytesIO()
        im.save(buf, format="PNG", bits=2, compress_level=1)
        return buf.getvalue(), b-a


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    lock = threading.Lock()

    def do_GET(self):
        with self.lock:
            self.serve_request()

    def serve_request(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self.send_error(403)
        url = urlsplit(self.path)
        extra = {}
        try:
            if url.path == "/":
                body, mime = (ROOT/"viewer.html").read_bytes(), "text/html; charset=utf-8"
            elif url.path == "/files":
                body = json.dumps([p.relative_to(DATA).as_posix() for p in FILES]).encode()
                mime = "application/json"
            elif url.path in ("/info", "/frame"):
                q = parse_qs(url.query)
                idx = int(q["id"][0])
                if not 0 <= idx < len(FILES):
                    raise ValueError("Ungültige Datei")
                if self.server.current != idx:
                    clip = Clip(FILES[idx])
                    if self.server.current is not None:
                        self.server.clip.file.close()
                    self.server.clip, self.server.current = clip, idx
                c = self.server.clip
                if url.path == "/info":
                    body = json.dumps(dict(origin=c.origin, duration=c.duration)).encode()
                    mime = "application/json"
                else:
                    t, w = int(q["t"][0]), int(q["w"][0])
                    if not (0 <= t < c.duration and 1 <= w <= 500000):
                        raise ValueError("Ungültiges Zeitfenster")
                    body, count = c.frame(t, w)
                    extra["X-Events"] = str(count)
                    mime = "image/png"
            else:
                return self.send_error(404)
            self.send_response(200)
        except Exception as exc:
            self.send_response(400)
            body, mime = str(exc).encode(), "text/plain; charset=utf-8"
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, val in extra.items():
            self.send_header(key, val)
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:
            pass


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
        server.current = None
        url = "http://127.0.0.1:8765/"
        print(url, "  |  Beenden mit Strg+C")
        webbrowser.open(url)
        server.serve_forever()

