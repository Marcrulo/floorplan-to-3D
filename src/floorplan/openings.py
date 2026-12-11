"""Doors, double doors and windows: classify gaps between wall ends by the symbols drawn in them."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from floorplan.model import Opening, Pt, Wall

MIN_W, MAX_W = 0.5, 2.6  # metres
ALIGN_DEG = 35.0  # a free wall end must point roughly at the gap
WINDOW_ALIGN_DEG = 20.0
ARC_MIN_DEG = 60.0
INK = 160
ANCHOR_FACTOR = 1.5  # max distance (in wall thicknesses) from anchoring node to the opening edge


@dataclass
class _Node:
    pos: Pt
    walls: list[tuple[str, str]]  # (wall id, "start" | "end")
    out: Pt | None = None  # free ends: unit direction pointing out of the wall


@dataclass
class _Cand:
    a: Pt  # centre-line nodes
    b: Pt
    fa: Pt  # opening edges (wall faces)
    fb: Pt
    kind: str
    score: float


def _key(p: Pt) -> tuple[float, float]:
    return (round(p[0], 2), round(p[1], 2))


def _nodes(walls: list[Wall]) -> dict[tuple[float, float], _Node]:
    nodes: dict[tuple[float, float], _Node] = {}
    for w in walls:
        for side, p, o in (("start", w.start, w.end), ("end", w.end, w.start)):
            n = nodes.setdefault(_key(p), _Node(p, []))
            n.walls.append((w.id, side))
            L = math.dist(p, o) or 1.0
            n.out = ((p[0] - o[0]) / L, (p[1] - o[1]) / L)
    for n in nodes.values():
        if len(n.walls) != 1:
            n.out = None
    return nodes


def _inside(img: np.ndarray, x: float, y: float) -> bool:
    xi, yi = int(round(x)), int(round(y))
    return 0 <= yi < img.shape[0] and 0 <= xi < img.shape[1] and bool(img[yi, xi])


def _exit(mask: np.ndarray, a: Pt, b: Pt) -> Pt | None:
    """First point on a->b outside the wall mask (None if the whole segment is wall)."""
    L = math.dist(a, b)
    for i in range(int(L) + 1):
        s = i / L if L else 0
        p = (a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s)
        if not _inside(mask, *p):
            return p
    return None


def _wall_fraction(mask: np.ndarray, a: Pt, b: Pt) -> float:
    n = max(1, int(math.dist(a, b)))
    hits = sum(_inside(mask, a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1))
    return hits / (n + 1)


def _arc_run(thin: np.ndarray, h: Pt, r: float, u: Pt, n: Pt) -> float:
    """Longest contiguous run (degrees) of thin-line hits on the quarter circle h + r(cos u + sin n)."""
    th = np.radians(np.arange(0, 91, 2))
    xs = np.round(h[0] + r * (np.cos(th) * u[0] + np.sin(th) * n[0])).astype(int)
    ys = np.round(h[1] + r * (np.cos(th) * u[1] + np.sin(th) * n[1])).astype(int)
    ok = (xs >= 0) & (ys >= 0) & (xs < thin.shape[1]) & (ys < thin.shape[0])
    hit = np.zeros(len(th), bool)
    hit[ok] = thin[ys[ok], xs[ok]]
    best = run = 0
    for v in hit:
        run = run + 1 if v else 0
        best = max(best, run)
    return max(0, best - 1) * 2.0


def _best_arc(thin: np.ndarray, h: Pt, r0: float, u: Pt, n: Pt, t: float) -> float:
    """Best arc run allowing the hinge to sit on either wall face and some slack in radius."""
    best = 0.0
    for k in np.linspace(-t / 2, t / 2, 5):
        hk = (h[0] + n[0] * k, h[1] + n[1] * k)
        for r in np.arange(0.85 * r0, 1.1 * r0 + 1, 2):
            best = max(best, _arc_run(thin, hk, r, u, n))
    return best


def _window_lines(ink: np.ndarray, fa: Pt, fb: Pt, t: float) -> int:
    """Number of distinct thin lines running along the gap inside the wall band."""
    L = math.dist(fa, fb)
    u = ((fb[0] - fa[0]) / L, (fb[1] - fa[1]) / L)
    n = (-u[1], u[0])
    ss = np.linspace(0.1, 0.9, max(10, int(0.8 * L)))
    lines, prev = 0, False
    for k in np.arange(-t / 2 - 2, t / 2 + 2.5, 1.0):
        cov = np.mean([_inside(ink, fa[0] + u[0] * s * L + n[0] * k, fa[1] + u[1] * s * L + n[1] * k) for s in ss])
        on = cov >= 0.6
        if on and not prev:
            lines += 1
        prev = on
    return lines


def _classify(thin: np.ndarray, ink: np.ndarray, fa: Pt, fb: Pt, t: float, window_ok: bool) -> tuple[str, float] | None:
    L = math.dist(fa, fb)
    u = ((fb[0] - fa[0]) / L, (fb[1] - fa[1]) / L)
    best: tuple[str, float] | None = None
    for side in (1, -1):
        n = (-u[1] * side, u[0] * side)
        for h, uu in ((fa, u), (fb, (-u[0], -u[1]))):
            run = _best_arc(thin, h, L, uu, n, t)
            if run >= ARC_MIN_DEG and (best is None or run / 90 > best[1]):
                best = ("door", run / 90)
        if best is None:
            ra = _best_arc(thin, fa, L / 2, u, n, t)
            rb = _best_arc(thin, fb, L / 2, (-u[0], -u[1]), n, t)
            if min(ra, rb) >= ARC_MIN_DEG:
                best = ("double_door", min(ra, rb) / 90)
    if best is None and window_ok and _window_lines(ink, fa, fb, t) >= 2:
        best = ("window", 0.5)
    return best


def detect_openings(gray: np.ndarray, mask: np.ndarray, walls: list[Wall], thickness: float,
                    px_per_m: float) -> tuple[list[Wall], list[Opening]]:
    t = thickness
    near_wall = cv2.dilate(mask.astype(np.uint8), np.ones((int(t // 2) * 2 + 5,) * 2, np.uint8)).astype(bool)
    ink = (gray < INK) & ~mask
    thin = cv2.dilate((ink & ~near_wall).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    nodes = _nodes(walls)
    keys = list(nodes)

    cands: list[_Cand] = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            na, nb = nodes[keys[i]], nodes[keys[j]]
            a, b = na.pos, nb.pos
            d = math.dist(a, b)
            if not (MIN_W * px_per_m - 2 * t <= d <= MAX_W * px_per_m + 2 * t) or (na.out is None and nb.out is None):
                continue
            u = ((b[0] - a[0]) / d, (b[1] - a[1]) / d)
            cos_al = math.cos(math.radians(ALIGN_DEG))
            if na.out is not None and na.out[0] * u[0] + na.out[1] * u[1] < cos_al:
                continue
            if nb.out is not None and -(nb.out[0] * u[0] + nb.out[1] * u[1]) < cos_al:
                continue
            fa, fb = _exit(mask, a, b), _exit(mask, b, a)
            # The anchoring wall points must sit at the opening, not further along a wall.
            if fa is None or fb is None or math.dist(a, fa) > ANCHOR_FACTOR * t or math.dist(b, fb) > ANCHOR_FACTOR * t:
                continue
            L = math.dist(fa, fb)
            if not (MIN_W * px_per_m <= L <= MAX_W * px_per_m) or _wall_fraction(mask, fa, fb) > 0.1:
                continue
            cos_w = math.cos(math.radians(WINDOW_ALIGN_DEG))
            window_ok = (na.out is not None and nb.out is not None
                         and na.out[0] * u[0] + na.out[1] * u[1] >= cos_w and -(nb.out[0] * u[0] + nb.out[1] * u[1]) >= cos_w)
            c = _classify(thin, ink, fa, fb, t, window_ok)
            if c:
                cands.append(_Cand(a, b, fa, fb, c[0], c[1]))

    # Keep the best candidate where several describe the same opening.
    cands.sort(key=lambda c: (-c.score, math.dist(c.fa, c.fb)))
    chosen: list[_Cand] = []
    for c in cands:
        mc = ((c.fa[0] + c.fb[0]) / 2, (c.fa[1] + c.fb[1]) / 2)
        Lc = math.dist(c.fa, c.fb)
        if all(math.dist(mc, ((o.fa[0] + o.fb[0]) / 2, (o.fa[1] + o.fb[1]) / 2)) >= 0.5 * min(Lc, math.dist(o.fa, o.fb))
               for o in chosen):
            chosen.append(c)

    by_id = {w.id: w for w in walls}
    out_walls = list(walls)
    bridges: list[Wall] = []
    for i, c in enumerate(chosen):
        th = [by_id[wid].thickness for n in (nodes[_key(c.a)], nodes[_key(c.b)]) if n.out is not None for wid, _ in n.walls]
        bridges.append(Wall(f"b{i}", c.a, c.b, float(np.mean(th)) if th else t))
    out_walls = _relink(out_walls + bridges)

    # Exterior: free space connected to the image border, with all openings closed.
    closed = mask.astype(np.uint8).copy()
    for w in bridges:
        cv2.line(closed, tuple(map(round, w.start)), tuple(map(round, w.end)), 1, max(1, int(round(w.thickness))))
    _, lab = cv2.connectedComponents((closed == 0).astype(np.uint8), connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}

    openings = []
    for i, c in enumerate(chosen):
        L = math.dist(c.fa, c.fb)
        u = ((c.fb[0] - c.fa[0]) / L, (c.fb[1] - c.fa[1]) / L)
        n = (-u[1], u[0])
        mid = ((c.fa[0] + c.fb[0]) / 2, (c.fa[1] + c.fb[1]) / 2)
        off = bridges[i].thickness + 0.3 * px_per_m
        ext = False
        for s in (1, -1):
            x, y = int(round(mid[0] + n[0] * off * s)), int(round(mid[1] + n[1] * off * s))
            if 0 <= y < lab.shape[0] and 0 <= x < lab.shape[1] and lab[y, x] in border:
                ext = True
            elif not (0 <= y < lab.shape[0] and 0 <= x < lab.shape[1]):
                ext = True
        openings.append(Opening(f"o{i}", c.kind, f"b{i}", mid, L, math.atan2(u[1], u[0]), ext))
    return out_walls, openings


def _relink(walls: list[Wall]) -> list[Wall]:
    """Join wall ends that meet at a point shared by exactly two walls."""
    at: dict[tuple[float, float], list[tuple[int, str]]] = {}
    for i, w in enumerate(walls):
        at.setdefault(_key(w.start), []).append((i, "start"))
        at.setdefault(_key(w.end), []).append((i, "end"))
    out = [replace(w, wall_at_start=None, wall_at_end=None) for w in walls]
    for ends in at.values():
        if len(ends) == 2:
            (i, si), (j, sj) = ends
            setattr(out[i], f"wall_at_{si}", walls[j].id)
            setattr(out[j], f"wall_at_{sj}", walls[i].id)
    return out
