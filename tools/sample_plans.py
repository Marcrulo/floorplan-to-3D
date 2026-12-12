"""A sample of real listing floor plans, to check detection changes against many agents' drawing styles.

    .venv/bin/python tools/sample_plans.py fetch                  # download the sample (once)
    .venv/bin/python tools/sample_plans.py run --save before.json # on the old code
    .venv/bin/python tools/sample_plans.py run --compare before.json  # on the new code: what changed

Plans with an answer key marked done (tools/label_plans.py) are also scored against it.

The plans come from FindDatBolig's database (the sibling project), which holds each home's link to its floor
plan on the agent's own image server. They go to plans/samples/, which is not committed: the images belong to
the listings' owners. The same seed picks the same homes while they are for sale.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sqlite3
import sys
import urllib.request
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "plans" / "samples"
DEFAULT_DB = ROOT.parent / "FindDatBolig" / "data" / "boliger.db"


def fetch(db: Path, per_chain: int, chains: int, seed: int) -> None:
    rows = sqlite3.connect(db).execute(
        "select case_id, realtor_chain, raw from listings where status = 'open' and raw like '%caseUrlFloorPlan%'")
    by_chain = collections.defaultdict(list)
    for case_id, chain, raw in rows:
        url = json.loads(raw).get("caseUrlFloorPlan")
        if url:
            by_chain[chain or "unknown"].append((case_id, url))
    rng = random.Random(seed)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    for chain, items in sorted(by_chain.items(), key=lambda kv: -len(kv[1]))[:chains]:
        for case_id, url in rng.sample(items, min(per_chain, len(items))):
            path = SAMPLES / f"{chain.replace(' ', '_').replace('/', '-')}-{case_id[:8]}.jpg"
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
                                            timeout=30) as r:
                    path.write_bytes(r.read())
                print("saved", path.name)
            except OSError as e:
                print("failed", chain, case_id[:8], e)


def run(save: Path | None, compare: Path | None) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    warnings.filterwarnings("ignore")
    from floorplan.image import load_gray
    from floorplan.pipeline import analyse
    sys.path.insert(0, str(ROOT / "tools"))
    from plan_labels import from_plan, score, summary

    results = {}
    for path in sorted(SAMPLES.glob("*.jpg")) + sorted(SAMPLES.glob("*.png")):
        try:
            plan, gray = analyse(str(path))
            kinds = [o.kind for o in plan.openings]
            results[path.name] = {"walls": len(plan.walls), "doors": kinds.count("door") + kinds.count("double_door"),
                                  "windows": kinds.count("window"), "rooms": len(plan.rooms),
                                  "scale": round(plan.scale_px_per_m, 1)}
            key = SAMPLES / "labels" / (path.name + ".json")
            truth = json.loads(key.read_text()) if key.exists() else None
            if truth and truth.get("done"):
                ratio = load_gray(str(path)).shape[1] / gray.shape[1]
                tol = (sorted(w.thickness for w in plan.walls)[len(plan.walls) // 2] if plan.walls else 10) * ratio
                results[path.name]["score"] = score(truth, from_plan(plan, ratio), tol)
        except Exception as e:  # noqa: BLE001 - one bad plan must not stop the survey
            results[path.name] = {"error": str(e)[:60]}
    before = json.loads(compare.read_text()) if compare else {}
    for name, r in results.items():
        line = r.get("error") or "{walls:3d} walls {doors:2d} doors {windows:2d} windows {rooms:2d} rooms {scale:6.1f} px/m".format(**r)
        old = before.get(name)
        mark = "" if not compare else ("  (new)" if old is None else "" if old == r else
                                       f"  was: {old.get('error') or '{walls} walls {doors} doors {windows} windows {rooms} rooms {scale} px/m'.format(**old)}")
        print(f"{name[:34]:34s} {line}{mark}")
        if "score" in r:
            was = f"  was: {summary(old['score'])}" if old and "score" in old and old["score"] != r["score"] else ""
            print(f"{'':34s} vs answer key: {summary(r['score'])}{was}")
    if save:
        save.write_text(json.dumps(results, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the sample")
    f.add_argument("--db", type=Path, default=DEFAULT_DB)
    f.add_argument("--per-chain", type=int, default=2)
    f.add_argument("--chains", type=int, default=8)
    f.add_argument("--seed", type=int, default=1)
    r = sub.add_parser("run", help="detect on every sample plan")
    r.add_argument("--save", type=Path)
    r.add_argument("--compare", type=Path)
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.db, a.per_chain, a.chains, a.seed)
    else:
        run(a.save, a.compare)


if __name__ == "__main__":
    main()
