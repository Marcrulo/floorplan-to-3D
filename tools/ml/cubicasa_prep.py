"""Turn CubiCasa5K (zip, as downloaded from Zenodo) into training pairs for the segmentation model.

    .venv/bin/python tools/ml/cubicasa_prep.py data/cubicasa5k.zip data/cc5k
    .venv/bin/python tools/ml/cubicasa_prep.py data/cubicasa5k.zip data/cc5k --groups high_quality colorful

For each plan: F1_scaled.png (the image the annotations are drawn in) in grey, and a label image of the
same size with one class per pixel (floorplan.segment.CLASSES), both resized so the plan's walls are
WALL_PX thick. Written as <split>/<group>-<id>.npz. Labels are drawn rooms first, then walls, then
windows and doors on top. Outdoor spaces and railings stay background.

CubiCasa5K is CC BY-NC-SA 4.0: research and personal use, and models trained on it share that license.
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from floorplan.segment import BACKGROUND, DOOR, ROOM, WALL, WALL_PX, WINDOW  # noqa: E402

NS = "{http://www.w3.org/2000/svg}"


def _matrix(el, m):
    t = el.get("transform")
    if t and t.startswith("matrix"):
        a, b, c, d, e, f = map(float, re.findall(r"[-\d.e]+", t))
        m = m @ np.array([[a, c, e], [b, d, f], [0, 0, 1]])
    return m


def shapes(svg: bytes) -> dict[str, list[np.ndarray]]:
    """Polygons by kind (room, wall, door, window) in F1_scaled pixels."""
    out = {"room": [], "wall": [], "door": [], "window": []}

    def walk(el, m):
        m = _matrix(el, m)
        cls = (el.get("class") or "").split()
        kind = cls[0] if cls else ""
        poly = el.find(NS + "polygon")
        key = {"Space": "room", "Wall": "wall", "Door": "door", "Window": "window"}.get(kind)
        if key and poly is not None and not (key == "room" and "Outdoor" in cls):
            p = np.array([[float(v) for v in q.split(",")] for q in poly.get("points").split()])
            if len(p) >= 3:
                out[key].append((m @ np.c_[p, np.ones(len(p))].T).T[:, :2])
        if kind in ("Door", "Window"):
            return
        for ch in el:
            walk(ch, m)
    walk(ET.fromstring(svg), np.eye(3))
    return out


def wall_thickness(walls: list[np.ndarray]) -> float | None:
    """Median short side of the walls' minimum-area rectangles."""
    t = [min(cv2.minAreaRect(w.astype(np.float32))[1]) for w in walls if len(w) >= 3]
    t = [v for v in t if v > 1]
    return float(np.median(t)) if t else None


def render(shape: tuple[int, int], polys: dict) -> np.ndarray:
    lab = np.full(shape, BACKGROUND, np.uint8)
    for key, cls in (("room", ROOM), ("wall", WALL), ("window", WINDOW), ("door", DOOR)):
        for p in polys[key]:
            cv2.fillPoly(lab, [np.round(p).astype(np.int32)], cls)
    return lab


def one(args) -> str:
    zpath, prefix, out = args
    z = zipfile.ZipFile(zpath)
    img = cv2.imdecode(np.frombuffer(z.read(prefix + "F1_scaled.png"), np.uint8), cv2.IMREAD_GRAYSCALE)
    polys = shapes(z.read(prefix + "model.svg"))
    t = wall_thickness(polys["wall"])
    if img is None or t is None:
        return "skip " + prefix
    lab = render(img.shape, polys)
    f = WALL_PX / t
    size = (max(1, round(img.shape[1] * f)), max(1, round(img.shape[0] * f)))
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    lab = cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST)
    buf = io.BytesIO()
    np.savez_compressed(buf, image=img, label=lab, scale=f)
    Path(out).write_bytes(buf.getvalue())
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("zip", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--groups", nargs="+", default=["high_quality", "colorful", "high_quality_architectural"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    z = zipfile.ZipFile(a.zip)
    jobs = []
    for split in ("train", "val", "test"):
        (a.out / split).mkdir(parents=True, exist_ok=True)
        for line in z.read(f"cubicasa5k/{split}.txt").decode().split():
            prefix = "cubicasa5k" + line.strip().rstrip("/") + "/"
            group, pid = prefix.split("/")[1:3]
            if group in a.groups:
                out = a.out / split / f"{group}-{pid}.npz"
                if not out.exists():
                    jobs.append((str(a.zip), prefix, str(out)))
    print(len(jobs), "plans to prepare")
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, jobs, chunksize=8))
    print(sum(r == "ok" for r in res), "prepared;", sum(r != "ok" for r in res), "skipped")


if __name__ == "__main__":
    main()
