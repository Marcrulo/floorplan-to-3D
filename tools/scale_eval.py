"""Scale evaluation: the scale the converter reads from a plan's labels, against the true scale.

    .venv/bin/python tools/scale_eval.py experiments
    .venv/bin/python tools/scale_eval.py experiments --lang eng        # another Tesseract language
    .venv/bin/python tools/scale_eval.py experiments --save before.json
    .venv/bin/python tools/scale_eval.py experiments --compare before.json

For each plan image (``plan.jpg`` in a folder, or any ``*.jpg`` / ``*.png`` directly under the dir) with a
``<image stem>.scale.json`` beside it -- ``{"px_per_m": 222, "tol": 0.03, "how": "..."}``, pixels per metre of
the ORIGINAL image, measured by hand -- it runs the pipeline's scale steps (``normalize_resolution ->
wall_mask -> read_words -> parse_labels -> door_leaves -> estimate_scale``) and gives each plan one outcome:

  ok        within ``tol`` of the truth (default 3 %)
  REFUSED   ScaleError: no scale; the user must pass --scale
  WRONG     a scale more than ``tol`` off. The worst outcome: the model comes out the wrong size, silently.

Plans without a truth file are listed with their estimate only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_TOL = 0.03


def _plans(root: Path):
    if root.is_file():
        yield root
        return
    for p in sorted(root.iterdir()):
        if p.is_dir() and (p / "plan.jpg").exists():
            yield p / "plan.jpg"
        elif p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.stem.endswith("-debug"):
            yield p


def evaluate(image: Path) -> dict:
    from floorplan import ocr
    from floorplan.image import load_gray, normalize_resolution, wall_mask
    from floorplan.openings import door_leaves
    from floorplan.scale import ScaleError, estimate_scale
    from floorplan.walls import vectorize_walls

    gray, factor = normalize_resolution(load_gray(str(image)))
    mask, t = wall_mask(gray)
    words = ocr.read_words(gray, mask)
    labels = ocr.parse_labels(words)
    leaves = door_leaves(gray, mask, vectorize_walls(mask, t), t, words)
    row = {"labels": len(labels.lengths), "pairs": len(labels.pairs), "doors": len(leaves), "estimate": None}
    try:
        row["estimate"] = estimate_scale(mask, labels.lengths, t, labels.pairs, gray, leaves) / factor
    except ScaleError:
        pass
    truth_file = image.with_name(image.stem + ".scale.json")
    if truth_file.exists():
        truth = json.loads(truth_file.read_text())
        row["truth"], row["tol"] = truth["px_per_m"], truth.get("tol", DEFAULT_TOL)
        if row["estimate"] is None:
            row["outcome"] = "REFUSED"
        else:
            row["error"] = row["estimate"] / row["truth"] - 1
            row["outcome"] = "ok" if abs(row["error"]) <= row["tol"] else "WRONG"
    return row


def run(root: Path, save: Path | None, compare: Path | None) -> int:
    before = json.loads(compare.read_text()) if compare else {}
    results = {}
    print(f"{'plan':42} {'labels':>6} {'pairs':>5} {'doors':>5} {'estimate':>9} {'truth':>7} {'error':>7}  outcome")
    for image in _plans(root):
        name = image.parent.name if image.name == "plan.jpg" else image.name
        r = results[name] = evaluate(image)
        est = f"{r['estimate']:.1f}" if r["estimate"] else "-"
        err = f"{r['error']:+.1%}" if "error" in r else ""
        line = (f"{name[:42]:42} {r['labels']:>6} {r['pairs']:>5} {r['doors']:>5} {est:>9} {r.get('truth', ''):>7} {err:>7}  "
                f"{r.get('outcome', '(no truth)')}")
        if (b := before.get(name)) and b.get("outcome") != r.get("outcome"):
            line += f"   (was {b.get('outcome')})"
        print(line)
    outcomes = [r["outcome"] for r in results.values() if "outcome" in r]
    print(f"\n{outcomes.count('ok')} ok, {outcomes.count('REFUSED')} refused, {outcomes.count('WRONG')} WRONG"
          f" of {len(outcomes)} plans with a true scale")
    if save:
        save.write_text(json.dumps(results, indent=1))
    return 1 if "WRONG" in outcomes else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir", type=Path, help="directory of plan folders or images, or one image")
    ap.add_argument("--lang", help="Tesseract language(s) for this run, e.g. eng or dan+eng")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--compare", type=Path)
    a = ap.parse_args()
    if a.lang:
        from floorplan import ocr
        ocr.LANG = a.lang
    sys.exit(run(a.dir, a.save, a.compare))


if __name__ == "__main__":
    main()
