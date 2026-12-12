"""Mark the true walls, doors, windows and texts of the sample plans in a browser: answer keys for the survey.

    .venv/bin/python tools/label_plans.py          # then open http://127.0.0.1:8765

Labels are saved as you go to plans/samples/labels/<image>.json (local only, like the images). Once a plan is
marked done, `tools/sample_plans.py run` scores the converter against it.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import urllib.parse
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "plans" / "samples"
LABELS = SAMPLES / "labels"
PAGE = Path(__file__).with_name("label_plans.html")
TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
_detect_lock = threading.Lock()


def images() -> dict[str, Path]:
    return {p.name: p for p in sorted(SAMPLES.iterdir()) if p.suffix.lower() in TYPES}


def label_path(name: str) -> Path:
    return LABELS / (name + ".json")


def detect(path: Path) -> dict:
    """The converter's own result for a plan, as labels to correct."""
    warnings.filterwarnings("ignore")
    from floorplan.image import load_gray
    from floorplan.pipeline import analyse
    from plan_labels import from_plan

    with _detect_lock:
        plan, gray = analyse(str(path))
    ratio = load_gray(str(path)).shape[1] / gray.shape[1]
    return from_plan(plan, ratio, path.name)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode())

    def _target(self, prefix: str) -> Path | None:
        name = urllib.parse.unquote(self.path[len(prefix):])
        return images().get(name)

    def log_message(self, *args) -> None:  # quiet
        pass

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/plans":
            out = []
            for name in images():
                lp = label_path(name)
                d = json.loads(lp.read_text()) if lp.exists() else None
                out.append({"name": name, "done": bool(d and d.get("done")),
                            "started": bool(d and (d["walls"] or d["openings"] or d["texts"]))})
            return self._json(out)
        if self.path.startswith("/img/"):
            p = self._target("/img/")
            return self._send(200, p.read_bytes(), TYPES[p.suffix.lower()]) if p else self._json({}, 404)
        if self.path.startswith("/api/labels/"):
            p = self._target("/api/labels/")
            if not p:
                return self._json({}, 404)
            lp = label_path(p.name)
            return self._json(json.loads(lp.read_text()) if lp.exists() else
                              {"image": p.name, "done": False, "walls": [], "openings": [], "texts": []})
        self._json({}, 404)

    def do_POST(self) -> None:
        if self.path.startswith("/api/detect/"):
            p = self._target("/api/detect/")
            if not p:
                return self._json({}, 404)
            try:
                return self._json(detect(p))
            except Exception as e:  # noqa: BLE001 - shown in the page
                return self._json({"error": str(e)}, 500)
        self._json({}, 404)

    def do_PUT(self) -> None:
        if not self.path.startswith("/api/labels/"):
            return self._json({}, 404)
        p = self._target("/api/labels/")
        if not p:
            return self._json({}, 404)
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        d["image"] = p.name
        LABELS.mkdir(parents=True, exist_ok=True)
        tmp = label_path(p.name).with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1))
        tmp.replace(label_path(p.name))
        self._json({"saved": True})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    if not SAMPLES.exists():
        sys.exit("No sample plans: run `tools/sample_plans.py fetch` first.")
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"Label the sample plans at http://127.0.0.1:{a.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
