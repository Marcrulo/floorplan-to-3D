"""Doors, windows and rooms against hand-made answer keys: what the door/window and room stages find.

    .venv/bin/python tools/key_eval.py experiments                  # score every plan with a key
    .venv/bin/python tools/key_eval.py experiments --save before.json
    .venv/bin/python tools/key_eval.py experiments --compare before.json
    .venv/bin/python tools/key_eval.py experiments --own-scale      # use the estimated scale instead
    .venv/bin/python tools/key_eval.py experiments --learned        # the learned model (models/seg.pt)

A key is a ``<image>.key.json`` beside the plan, in pixels of the ORIGINAL image:

    {"by": "who marked it, when", "notes": "what was hard to decide",
     "openings": [{"kind": "door" | "window", "a": [x, y], "b": [x, y]}],   # the opening's two ends
     "rooms":    [{"name": "Stue", "at": [x, y]}]}                          # a point inside each room

Rules for marking: a gap with no door leaf or window drawn in it is an open passage, not an opening; a double
door is one door; cupboard doors and outdoor spaces (altan, terrasse) are left out; a room is each indoor
space the plan names, even when it is open to the next.

By default each plan is run at its true scale from ``<image>.scale.json`` (if there is one), so a scale miss
does not hide how the later stages do: scale has its own check, tools/scale_eval.py.

Scores are hits/true (+false finds). An opening is found when a detected one of the same kind has its middle
within half the true opening's width (at least one wall thickness) of the true middle. A room is found when a
detected room's outline contains its point; one outline holding two true rooms finds only one of them.
"named" counts found rooms whose detected name is the true one.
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
sys.path.insert(0, str(ROOT / "tools"))


def _plans(root: Path):
    paths = [root] if root.is_file() else [
        p / "plan.jpg" if p.is_dir() else p for p in sorted(root.iterdir())
        if (p.is_dir() and (p / "plan.jpg").exists()) or p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    for p in paths:
        if p.with_name(p.stem + ".key.json").exists():
            yield p


def _norm(s: str) -> str:
    return "".join(ch for ch in s.casefold() if ch.isalnum())


def score_rooms(true: list[dict], found: list[dict]) -> dict:
    """found: [{"name", "poly": [[x, y], ...]}] in original pixels."""
    def close(t, f):
        d = cv2.pointPolygonTest(np.array(f["poly"], np.float32), (float(t["at"][0]), float(t["at"][1])), True)
        return -d if d >= 0 else None  # deeper inside first

    pairs = sorted((d, i, j) for i, t in enumerate(true) for j, f in enumerate(found)
                   if (d := close(t, f)) is not None)
    ti, fj, named = set(), set(), 0
    for _, i, j in pairs:  # one to one, as plan_labels._match
        if i not in ti and j not in fj:
            ti.add(i)
            fj.add(j)
            named += _norm(true[i]["name"]) == _norm(found[j]["name"] or "")
    hits, misses, false = len(ti), len(true) - len(ti), len(found) - len(fj)
    return {"rooms": [hits, misses, false], "named": named}


def evaluate(image: Path, own_scale: bool, learned: bool = False) -> dict:
    from floorplan.image import load_gray
    from floorplan.pipeline import analyse
    from plan_labels import KINDS, _match, _mid

    key = json.loads(image.with_name(image.stem + ".key.json").read_text())
    truth_scale = image.with_name(image.stem + ".scale.json")
    scale = None if own_scale or not truth_scale.exists() else json.loads(truth_scale.read_text())["px_per_m"]
    plan, gray = analyse(str(image), scale=scale, learned=learned)
    ratio = load_gray(str(image)).shape[1] / gray.shape[1]
    tol = (sorted(w.thickness for w in plan.walls)[len(plan.walls) // 2] if plan.walls else 10) * ratio

    found = []
    for o in plan.openings:
        dx, dy = math.cos(o.angle) * o.width / 2, math.sin(o.angle) * o.width / 2
        (cx, cy) = o.center
        found.append({"kind": KINDS[o.kind], "a": [(cx - dx) * ratio, (cy - dy) * ratio],
                      "b": [(cx + dx) * ratio, (cy + dy) * ratio]})
    row = {}
    for kind in ("door", "window"):
        t = [o for o in key["openings"] if o["kind"] == kind]
        f = [o for o in found if o["kind"] == kind]

        def close(a, b):
            d = math.dist(_mid(a), _mid(b))
            return d if d <= max(tol, math.dist(a["a"], a["b"]) / 2) else None
        row[kind + "s"] = list(_match(t, f, close))
    rooms = [{"name": r.name, "poly": (np.array(r.polygon) * ratio).tolist()} for r in plan.rooms]
    row.update(score_rooms(key["rooms"], rooms))
    return row


def _fmt(row: dict) -> str:
    if "error" in row:
        return row["error"]

    def hmf(k):
        h, m, f = row[k]
        return f"{h:2d}/{h + m:<2d}" + (f" +{f:<2d}" if f else "    ")
    return f"{hmf('doors')}  {hmf('windows')}  {hmf('rooms')}  {row['named']:2d}"


def run(root: Path, save: Path | None, compare: Path | None, own_scale: bool, learned: bool = False) -> None:
    warnings.filterwarnings("ignore")
    before = json.loads(compare.read_text()) if compare else {}
    results, total = {}, {"doors": [0, 0, 0], "windows": [0, 0, 0], "rooms": [0, 0, 0], "named": 0}
    print(f"{'plan':34s} {'doors':10s} {'windows':10s} {'rooms':10s} named")
    for image in _plans(root):
        name = image.parent.name if image.name == "plan.jpg" else image.name
        try:
            row = evaluate(image, own_scale, learned)
            for k in ("doors", "windows", "rooms"):
                total[k] = [a + b for a, b in zip(total[k], row[k])]
            total["named"] += row["named"]
        except Exception as e:  # noqa: BLE001 - one bad plan must not stop the check
            row = {"error": f"error: {str(e)[:70]}"}
        results[name] = row
        old = before.get(name)
        was = f"   was {_fmt(old)}" if old and old != row else ""
        print(f"{name[:34]:34s} {_fmt(row)}{was}")
    print(f"{'all':34s} {_fmt(total)}")
    if save:
        save.write_text(json.dumps(results, indent=1, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir", type=Path, help="directory of plan folders or images, or one image")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--learned", action="store_true", help="the learned model's walls, openings and rooms")
    ap.add_argument("--own-scale", action="store_true", help="use the estimated scale, not the true one")
    a = ap.parse_args()
    run(a.dir, a.save, a.compare, a.own_scale, a.learned)


if __name__ == "__main__":
    main()
