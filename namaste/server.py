#!/usr/bin/env python3
"""Local page for collecting "namaste" wake-word recordings.

Each take is saved as 16 kHz mono 16-bit PCM WAV under namaste/real_samples/,
the format microWakeWord training expects.

Listens on this computer only.

    python namaste/server.py
    open http://127.0.0.1:8765
"""

from __future__ import annotations

import json
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = "127.0.0.1"
PORT = 8765
ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
SAMPLES = ROOT / "real_samples"
MAX_BYTES = 2_000_000
NAME_RE = re.compile(r"^namaste_(\d+)\.wav$")
SAVE_LOCK = threading.Lock()


def next_sample_path() -> Path:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    highest = 0
    for path in SAMPLES.glob("namaste_*.wav"):
        match = NAME_RE.match(path.name)
        if match:
            highest = max(highest, int(match.group(1)))
    return SAMPLES / f"namaste_{highest + 1:04d}.wav"


def sample_count() -> int:
    if not SAMPLES.is_dir():
        return 0
    return sum(1 for path in SAMPLES.glob("namaste_*.wav") if NAME_RE.match(path.name))


def is_wav(data: bytes) -> bool:
    return len(data) > 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


class RecorderServer(ThreadingHTTPServer):
    # Windows returns access-denied when SO_REUSEADDR is set on this port.
    allow_reuse_address = False

    def get_request(self):
        conn, addr = super().get_request()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return conn, addr


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/samples":
            self._json(200, {"count": sample_count()})
            return
        if path in ("/", "/index.html"):
            self._file(STATIC / "index.html", "text/html; charset=utf-8")
            return
        if path == "/app.js":
            self._file(STATIC / "app.js", "text/javascript; charset=utf-8")
            return
        if path == "/style.css":
            self._file(STATIC / "style.css", "text/css; charset=utf-8")
            return
        self._json(404, {"error": "Not found"})

    def _file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            self._json(404, {"error": "Not found"})
            return
        self._send(200, path.read_bytes(), content_type)

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/api/samples":
            self._json(404, {"error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 44 or length > MAX_BYTES:
            self._json(400, {"error": "Recording is empty or too long."})
            return
        data = self.rfile.read(length)
        if not is_wav(data):
            self._json(400, {"error": "Expected a WAV file."})
            return
        with SAVE_LOCK:
            dest = next_sample_path()
            dest.write_bytes(data)
            count = sample_count()
        print(f"saved {dest.name} ({len(data)} bytes)")
        self._json(200, {"file": dest.name, "count": count})


def main() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    server = RecorderServer((HOST, PORT), Handler)
    print(f"Namaste recorder at http://{HOST}:{PORT}")
    print(f"Samples save to {SAMPLES}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
