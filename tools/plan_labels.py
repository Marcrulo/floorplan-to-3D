"""Answer keys for sample plans: what a person marked on a plan, and how a detected plan scores against it.

A label file holds, in pixels of the original image:

    {"image": "EDC-90256a6e.jpg", "done": true,
     "walls":    [{"a": [x, y], "b": [x, y]}],                  # centre lines, drawn straight through openings
     "openings": [{"kind": "door" | "window", "a": [x, y], "b": [x, y]}],   # the opening's two ends along its wall
     "texts":    [{"text": "Stue", "at": [x, y]}]}              # room names and floor titles

A plan without a door or window in a gap (an open passage) has no opening there.
"""
from __future__ import annotations

import math

import numpy as np

KINDS = {"door": "door", "double_door": "door", "window": "window"}


def _r(p, ratio: float) -> list[float]:
    return [round(p[0] * ratio, 1), round(p[1] * ratio, 1)]


def _centroid(poly) -> tuple[float, float]:
    xs, ys = np.array([p[0] for p in poly]), np.array([p[1] for p in poly])
    cross = xs * np.roll(ys, -1) - np.roll(xs, -1) * ys
    a = cross.sum() / 2
    if abs(a) < 1e-9:
        return float(xs.mean()), float(ys.mean())
    return (float(((xs + np.roll(xs, -1)) * cross).sum() / (6 * a)),
            float(((ys + np.roll(ys, -1)) * cross).sum() / (6 * a)))


def from_plan(plan, ratio: float, image: str = "") -> dict:
    """Labels from a detected plan (in pixels of the normalised image; ratio = original / normalised size)."""
    openings = []
    for o in plan.openings:
        dx, dy = math.cos(o.angle) * o.width / 2, math.sin(o.angle) * o.width / 2
        cx, cy = o.center
        openings.append({"kind": KINDS[o.kind], "a": _r((cx - dx, cy - dy), ratio), "b": _r((cx + dx, cy + dy), ratio)})
    texts = [{"text": r.name, "at": _r(_centroid(r.polygon), ratio)} for r in plan.rooms if r.name]
    texts += [{"text": lb.text, "at": _r(lb.position, ratio)} for lb in plan.labels]
    return {"image": image, "done": False,
            "walls": [{"a": _r(w.start, ratio), "b": _r(w.end, ratio)} for w in plan.walls],
            "openings": openings, "texts": texts}


def _points(segs, step: float = 2.0) -> np.ndarray:
    pts = []
    for a, b in segs:
        n = max(1, int(math.dist(a, b) / step))
        t = np.linspace(0, 1, n + 1)[:, None]
        pts.append(np.array(a) * (1 - t) + np.array(b) * t)
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def _near(pts: np.ndarray, segs, tol: float) -> np.ndarray:
    """Which points lie within tol of any segment."""
    if not len(pts) or not segs:
        return np.zeros(len(pts), bool)
    a = np.array([s[0] for s in segs], float)
    d = np.array([s[1] for s in segs], float) - a
    ll = np.maximum((d ** 2).sum(1), 1e-9)
    hit = np.zeros(len(pts), bool)
    for i in range(0, len(pts), 2000):
        p = pts[i:i + 2000, None, :]
        t = np.clip(((p - a) * d).sum(2) / ll, 0, 1)
        dist = np.sqrt(((p - (a + t[..., None] * d)) ** 2).sum(2))
        hit[i:i + 2000] = (dist <= tol).any(1)
    return hit


def _match(true: list, found: list, close) -> tuple[int, int, int]:
    """Greedy one-to-one matching, nearest pairs first: (hits, misses, false finds)."""
    pairs = sorted((d, i, j) for i, t in enumerate(true) for j, f in enumerate(found)
                   if (d := close(t, f)) is not None)
    ti, fj = set(), set()
    for _, i, j in pairs:
        if i not in ti and j not in fj:
            ti.add(i)
            fj.add(j)
    return len(ti), len(true) - len(ti), len(found) - len(fj)


def _mid(o) -> tuple[float, float]:
    return ((o["a"][0] + o["b"][0]) / 2, (o["a"][1] + o["b"][1]) / 2)


def score(truth: dict, found: dict, tol: float) -> dict:
    """How a detected plan (as labels, from_plan) matches the truth. tol: how far apart, in pixels of the
    original image, a wall may be from its true place (about one wall thickness).

    walls: share of the true walls' length found, and share of the found length that is a true wall.
    doors, windows, texts: [hits, misses, false finds]. An opening counts as found when one of the same kind
    has its middle within half the true opening's width (at least tol) of the true middle; a text when the same
    words (case ignored) are found anywhere.
    """
    tw = [(w["a"], w["b"]) for w in truth["walls"]]
    fw = [(w["a"], w["b"]) for w in found["walls"]]
    tp, fp = _points(tw), _points(fw)
    out = {"wall_recall": round(float(_near(tp, fw, tol).mean()), 2) if len(tp) else None,
           "wall_precision": round(float(_near(fp, tw, tol).mean()), 2) if len(fp) else None}
    for kind in ("door", "window"):
        t = [o for o in truth["openings"] if o["kind"] == kind]
        f = [o for o in found["openings"] if o["kind"] == kind]

        def close(a, b):
            d = math.dist(_mid(a), _mid(b))
            return d if d <= max(tol, math.dist(a["a"], a["b"]) / 2) else None
        out[kind + "s"] = list(_match(t, f, close))
    norm = lambda s: " ".join(s.casefold().split())  # noqa: E731
    out["texts"] = list(_match(truth["texts"], found["texts"],
                               lambda a, b: math.dist(a["at"], b["at"]) if norm(a["text"]) == norm(b["text"]) else None))
    return out


def summary(s: dict) -> str:
    def hmf(k):
        h, m, f = s[k]
        return f"{k} {h}/{h + m}" + (f" +{f}" if f else "")
    walls = f"walls {s['wall_recall']:.0%} found, {s['wall_precision']:.0%} right" if s["wall_recall"] is not None else "no walls"
    return ", ".join([walls, hmf("doors"), hmf("windows"), hmf("texts")])
