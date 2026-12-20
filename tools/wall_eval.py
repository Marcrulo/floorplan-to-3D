"""Wall-only evaluation: how faithfully the wall detector traces a plan's walls, with no
dependence on scale or OCR -- so plans whose scale cannot be read are measured too.

    .venv/bin/python tools/wall_eval.py experiments            # score every plan under a dir
    .venv/bin/python tools/wall_eval.py experiments --save before.json
    .venv/bin/python tools/wall_eval.py experiments --compare before.json
    .venv/bin/python tools/wall_eval.py experiments --debug    # also write *-wall-debug.png

For each plan image (``plan.jpg`` in a folder, or any ``*.jpg`` / ``*.png`` directly under the
dir) it runs ``normalize_resolution -> wall_mask -> vectorize_walls`` and reports, in pixels of
the *normalised* image:

  walls       number of wall segments
  length      total centre-line length
  ink-recall  of the plan's line ink -- a FIXED, detector-independent reference (dark + grey
              strokes, skeletonised, long components only) -- the share within ``tol`` of a
              detected wall centre line. Rises as thin walls the mask currently drops get
              recovered. It is a proxy: furniture edges and dimension lines are ink too, so the
              absolute value sits below 1; the change between code versions is what matters.
  precision   of the detected centre-line length, the share that lies on actual ink (within
              ``tol``). Guards against walls drawn where there is no stroke.

``tol`` is one wall thickness. If a ``<image>.wall.json`` answer key sits beside a plan
(``{"walls": [{"a": [x, y], "b": [x, y]}]}`` in pixels of the ORIGINAL image -- straight centre
lines through openings), true wall recall / precision against it are reported as well.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

INK_DARK = 165  # catches grey double-line walls (EDC) as well as solid black ones
INK_MIN_LEN = 1.3  # a reference ink component must span at least this many wall thicknesses


def _ink_reference(gray: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    """(full ink mask, skeleton of long ink components): where the plan actually has strokes."""
    from skimage.morphology import skeletonize

    ink = (gray < INK_DARK).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]) >= INK_MIN_LEN * t
    long_ink = keep[lab]
    skel = skeletonize(long_ink)
    return ink.astype(bool), skel


def _wall_lines(walls, shape: tuple[int, int], width: int = 1) -> np.ndarray:
    canvas = np.zeros(shape, np.uint8)
    for w in walls:
        cv2.line(canvas, tuple(np.round(w.start).astype(int)), tuple(np.round(w.end).astype(int)), 1, width)
    return canvas.astype(bool)


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def _coverage(walls, gray: np.ndarray, t: float) -> tuple[dict, np.ndarray]:
    tol = max(2, int(round(t)))
    ink_full, ink_skel = _ink_reference(gray, t)
    detected = _wall_lines(walls, gray.shape)
    missed = ink_skel & ~_dilate(detected, tol)
    recall = 1.0 - (missed.sum() / ink_skel.sum()) if ink_skel.sum() else None
    on_ink = detected & _dilate(ink_full, tol)
    precision = (on_ink.sum() / detected.sum()) if detected.sum() else None
    stats = {"ink_recall": round(recall, 3) if recall is not None else None,
             "precision": round(precision, 3) if precision is not None else None}
    return stats, missed


def _truth_score(walls, key: dict, factor: float, t: float) -> dict:
    """True wall recall / precision against a hand-marked answer key (original px)."""
    sys.path.insert(0, str(ROOT / "tools"))
    from plan_labels import _near, _points

    tw = [((w["a"][0] * factor, w["a"][1] * factor), (w["b"][0] * factor, w["b"][1] * factor))
          for w in key["walls"]]
    fw = [(w.start, w.end) for w in walls]
    tol = max(2.0, t)
    tp, fp = _points(tw), _points(fw)
    return {"true_recall": round(float(_near(tp, fw, tol).mean()), 3) if len(tp) else None,
            "true_precision": round(float(_near(fp, tw, tol).mean()), 3) if len(fp) else None}


def _debug(gray: np.ndarray, walls, missed: np.ndarray, out: Path) -> None:
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    img[missed] = (0, 215, 255)  # yellow: reference ink with no detected wall near it
    for w in walls:
        cv2.line(img, tuple(np.round(w.start).astype(int)), tuple(np.round(w.end).astype(int)), (0, 0, 255), 2)
        for p in (w.start, w.end):
            cv2.circle(img, tuple(np.round(p).astype(int)), 3, (255, 0, 0), -1)
    cv2.imwrite(str(out), img)


def _plans(root: Path):
    folder = sorted(p / "plan.jpg" for p in root.iterdir() if p.is_dir() and (p / "plan.jpg").exists())
    loose = [] if folder else sorted(list(root.glob("*.jpg")) + list(root.glob("*.png")))
    for p in folder or loose:
        yield (p.parent.name if p.name == "plan.jpg" else p.stem), p


def run(root: Path, save: Path | None, compare: Path | None, debug: bool) -> None:
    warnings.filterwarnings("ignore")
    from floorplan.image import load_gray, normalize_resolution, wall_mask
    from floorplan.walls import vectorize_walls

    results: dict[str, dict] = {}
    for name, path in _plans(root):
        try:
            gray, factor = normalize_resolution(load_gray(str(path)))
            mask, t = wall_mask(gray)
            walls = vectorize_walls(mask, t)
            length = sum(math.dist(w.start, w.end) for w in walls)
            stats, missed = _coverage(walls, gray, t)
            r = {"walls": len(walls), "length": round(length), "t": round(t, 1), **stats}
            key = path.with_name(path.stem + ".wall.json")
            if not key.exists():
                key = path.parent / "walls.json"
            if key.exists():
                r.update(_truth_score(walls, json.loads(key.read_text()), factor, t))
            results[name] = r
            if debug:
                _debug(gray, walls, missed, path.with_name(path.stem + "-wall-debug.png"))
        except Exception as e:  # noqa: BLE001 - one bad plan must not stop the survey
            results[name] = {"error": str(e)[:70]}

    before = json.loads(compare.read_text()) if compare else {}
    for name, r in results.items():
        if "error" in r:
            print(f"{name[:32]:32s} ERROR {r['error']}")
            continue
        extra = ""
        if "true_recall" in r:
            extra = f"  | truth: recall {r['true_recall']:.0%} precision {r['true_precision']:.0%}"
        line = (f"{name[:32]:32s} {r['walls']:3d} walls  len {r['length']:6d}  "
                f"ink-recall {r['ink_recall']:.0%}  precision {r['precision']:.0%}{extra}")
        print(line)
        old = before.get(name)
        if old and "error" not in old:
            d_w = r["walls"] - old["walls"]
            d_r = (r["ink_recall"] - old["ink_recall"]) * 100
            d_p = (r["precision"] - old["precision"]) * 100
            if d_w or abs(d_r) >= 0.5 or abs(d_p) >= 0.5:
                print(f"{'':32s} was {old['walls']:3d} walls, ink-recall {old['ink_recall']:.0%}, "
                      f"precision {old['precision']:.0%}  (dw {d_w:+d}, drecall {d_r:+.1f}pt, dprec {d_p:+.1f}pt)")
    if save:
        save.write_text(json.dumps(results, indent=1))
        print(f"\nsaved {save}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir", type=Path, help="directory of plan folders or images")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--debug", action="store_true", help="write <plan>-wall-debug.png")
    a = ap.parse_args()
    run(a.dir, a.save, a.compare, a.debug)


if __name__ == "__main__":
    main()
