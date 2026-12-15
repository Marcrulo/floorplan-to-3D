"""floorplan2sh3d-gui: paste a listing link in the browser, get the home as a Sweet Home 3D file.

    floorplan2sh3d-gui                 # serves http://127.0.0.1:8766 and opens it in the browser

The page talks to a small local server (standard library only) that runs the conversion in a background
thread and reports its progress; the server only answers on this machine.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import shutil
import subprocess
import threading
import urllib.parse
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

import pytesseract

from floorplan.listing import ListingError
from floorplan.listing.convert import ListingResult, convert_listing, describe

SH3D_FLATPAK = "com.sweethome3d.Sweethome3d"
SH3D_PREFERENCES = Path.home() / ".eteks" / "sweethome3d" / "preferences.xml"
TESSERACT_HINT = "Install Tesseract with Danish support: sudo apt install tesseract-ocr tesseract-ocr-dan"
PAGE = Path(__file__).with_name("gui.html")
DEFAULT_PORT = 8766
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def use_centimetres(prefs: Path = SH3D_PREFERENCES) -> None:
    """Sweet Home 3D shows lengths in a unit it takes from the locale (inches and feet under en_US); a Danish
    home is measured in centimetres. A running Sweet Home 3D keeps its own setting and writes it back."""
    entry = '<entry key="extensibleUnit">CENTIMETER</entry>'
    if not prefs.exists():
        prefs.parent.mkdir(parents=True, exist_ok=True)
        prefs.write_text('<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
                         '<!DOCTYPE properties SYSTEM "http://java.sun.com/dtd/properties.dtd">\n'
                         f'<properties>\n{entry}\n</properties>\n', encoding="utf-8")
        return
    text = prefs.read_text(encoding="utf-8")
    new, n = re.subn(r'<entry key="extensibleUnit">[^<]*</entry>', entry, text)
    if n == 0:
        new = text.replace("</properties>", f"{entry}\n</properties>")
    if new != text:
        prefs.write_text(new, encoding="utf-8")


def open_in_sweet_home_3d(path: Path) -> None:
    """The Sweet Home 3D Flatpak if installed, else whatever the desktop opens .sh3d files with; in centimetres."""
    try:
        use_centimetres()
    except OSError:
        pass  # the plan still opens, in whatever unit Sweet Home 3D last used
    flatpak = shutil.which("flatpak")
    if flatpak and subprocess.run([flatpak, "info", SH3D_FLATPAK], capture_output=True).returncode == 0:
        subprocess.Popen([flatpak, "run", SH3D_FLATPAK, str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def open_folder(path: Path) -> None:
    subprocess.Popen(["xdg-open", str(path)])


@dataclass
class Job:
    url: str
    lines: list[str] = field(default_factory=list)
    state: str = "running"                    # running | done | error
    result: ListingResult | None = None

    def floor_files(self, i: int) -> tuple[Path | None, Path | None]:
        """The downloaded plan of floor i and the image of what was detected on it, where they exist."""
        if not self.result or not 0 <= i < len(self.result.floors):
            return None, None
        image = self.result.floors[i].image
        if not image or not image.exists():
            return None, None
        debug = image.with_name(image.stem + "-debug.png")
        return image, debug if debug.exists() else None

    def as_json(self, since: int = 0) -> dict:
        d: dict = {"state": self.state, "lines": self.lines[since:], "next": len(self.lines)}
        if self.result:
            r = self.result
            d.update(name=r.name, folder=str(r.folder), sh3d=r.sh3d.name if r.sh3d else None,
                     floors=[{"caption": f.caption, "ok": f.ok, "reason": f.reason,
                              "image": self.floor_files(i)[0] is not None,
                              "debug": self.floor_files(i)[1] is not None}
                             for i, f in enumerate(r.floors)])
        return d


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int = DEFAULT_PORT, convert: Callable[..., ListingResult] = convert_listing,
                 out_root: Path = Path("plans/out"),
                 open_sh3d: Callable[[Path], None] = open_in_sweet_home_3d,
                 open_dir: Callable[[Path], None] = open_folder):
        super().__init__(("127.0.0.1", port), Handler)
        self.convert, self.out_root = convert, Path(out_root)
        self.open_sh3d, self.open_dir = open_sh3d, open_dir
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self._ids = itertools.count(1)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/"

    def busy(self) -> bool:
        return any(j.state == "running" for j in self.jobs.values())

    def start(self, url: str) -> str | None:
        """A new conversion's id, or None while another one is running."""
        with self.lock:
            if self.busy():
                return None
            job_id = str(next(self._ids))
            job = self.jobs[job_id] = Job(url)
        threading.Thread(target=self._work, args=(job,), daemon=True).start()
        return job_id

    def _work(self, job: Job) -> None:
        def say(line: str) -> None:
            with self.lock:
                job.lines.append(line)

        try:
            result = self.convert(job.url, self.out_root, progress=say)
        except ListingError as e:
            message = str(e)
        except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError) as e:
            message = f"Text recognition failed ({e}). {TESSERACT_HINT}"
        except Exception as e:  # noqa: BLE001 - shown in the page rather than lost in a thread
            message = f"Something went wrong: {e or type(e).__name__}"
        else:
            with self.lock:
                job.lines += ["", *describe(result)]
                job.result, job.state = result, "done"
            return
        with self.lock:
            job.lines.append(message)
            job.state = "error"


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_message(self, *args) -> None:  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json", extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode())

    def _file(self, path: Path | None, ctype: str | None = None, download: bool = False) -> None:
        if path is None or not path.is_file():
            return self._json({"error": "not found"}, 404)
        extra = {}
        if download:
            extra["Content-Disposition"] = f"attachment; filename*=UTF-8''{urllib.parse.quote(path.name)}"
        self._send(200, path.read_bytes(), ctype or IMAGE_TYPES.get(path.suffix.lower(), "application/octet-stream"),
                   extra)

    def _local(self) -> bool:
        """Only this machine's own pages: a page on another site can't drive the server, nor can a renamed host."""
        port = self.server.server_address[1]
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin == f"http://{self.headers['Host']}"

    def _route(self) -> tuple[list[str], dict]:
        parsed = urllib.parse.urlsplit(self.path)
        parts = [urllib.parse.unquote(p) for p in parsed.path.strip("/").split("/") if p]
        return parts, dict(urllib.parse.parse_qsl(parsed.query))

    def _job(self, job_id: str) -> Job | None:
        return self.server.jobs.get(job_id)

    def do_GET(self) -> None:
        if not self._local():
            return self._json({"error": "forbidden"}, 403)
        parts, query = self._route()
        if not parts:
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if parts == ["api", "latest"]:  # so a reloaded page picks up where it was
            with self.server.lock:
                latest = max(self.server.jobs, key=int, default=None)
                return self._json({"job": latest, "url": self.server.jobs[latest].url if latest else None})
        if parts[:2] != ["api", "jobs"] or len(parts) < 3 or not (job := self._job(parts[2])):
            return self._json({"error": "not found"}, 404)
        rest = parts[3:]
        if not rest:
            with self.server.lock:
                return self._json(job.as_json(int(query.get("since", 0) or 0)))
        if len(rest) == 2 and rest[0] in ("image", "debug") and rest[1].isdigit():
            image, debug = job.floor_files(int(rest[1]))
            return self._file(image if rest[0] == "image" else debug)
        if rest == ["sh3d"]:
            return self._file(job.result.sh3d if job.result else None, "application/octet-stream", download=True)
        self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        # JSON only: a plain form on another site can't send it without the browser asking this server first.
        if not self._local() or self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self._json({"error": "forbidden"}, 403)
        parts, _ = self._route()
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except json.JSONDecodeError:
            return self._json({"error": "bad request"}, 400)
        if parts == ["api", "convert"]:
            url = str(body.get("url", "")).strip()
            if not url:
                return self._json({"error": "Paste a listing link first."}, 400)
            job_id = self.server.start(url)
            if job_id is None:
                return self._json({"error": "A conversion is already running."}, 409)
            return self._json({"job": job_id})
        if len(parts) == 5 and parts[:2] == ["api", "jobs"] and parts[3] == "open" and (job := self._job(parts[2])):
            r = job.result
            if parts[4] == "sh3d" and r and r.sh3d:
                self.server.open_sh3d(r.sh3d)
                return self._json({"opened": True})
            if parts[4] == "folder" and r:
                self.server.open_dir(r.folder)
                return self._json({"opened": True})
        self._json({"error": "not found"}, 404)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paste a listing link in the browser, get a Sweet Home 3D file.")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--out", type=Path, default=Path("plans/out"), help="where each home's folder goes")
    ap.add_argument("--no-browser", action="store_true", help="don't open the page in the browser")
    a = ap.parse_args(argv)
    server = Server(a.port, out_root=a.out)
    print(f"Floor plan → Sweet Home 3D at {server.url}  (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(0.3, webbrowser.open, args=(server.url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
