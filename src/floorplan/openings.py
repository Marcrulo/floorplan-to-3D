"""Doors, double doors and windows: classify gaps between wall ends by the symbols drawn in them."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from floorplan.image import DARK
from floorplan.model import Opening, Pt, Wall
from floorplan.ocr import Word
from floorplan.walls import SNAP_DEG

MIN_W, MAX_DOOR_W, MAX_WINDOW_W = 0.5, 2.6, 3.6  # metres; patio windows are wider than any door
MIN_WINDOW_W = 0.3  # metres; a window sharing its gap with a door
DOUBLE_DOOR_MIN_W = 1.2  # metres
GLAZING_MIN_PX = 3  # ink pixels across the wall band where a window is drawn: three thin lines, or a band
WINDOW_ALIGN_DEG = 20.0  # windows sit in straight walls: on both sides a wall points at the gap
# Quarter-circle doors have no direction rule: they can hinge at a wall end that turns a corner; the arc symbol,
# the anchor distance and the clear-gap check are what qualify them.
ARC_MIN_DEG = 60.0
# home.dk draws a door as its leaf opened part-way (about 45 degrees) with a short arc from the far jamb to the
# leaf's tip: too little arc on its own, so the straight leaf is the evidence, with some arc beside it (a door
# in a corner has most of its arc hidden against the next wall).
LEAF_DEG = (30, 75)
LEAF_ARC_MIN_DEG = 15.0
SWING_MAX_INK = 0.08  # share of a door's swing other strokes may cover
INK = 200  # strokes: door arcs and leaves are drawn as light as grey ~165 (EDC)
DARK_INK = 160
BEHIND_COS = 0.5  # a gap pointing more than 120° away from a free end's direction runs back along its wall
PIER_MIN_PX = 3
ANCHOR_FACTOR = 1.5  # max distance (in wall thicknesses) from anchoring node to the opening edge
TEXT_MIN_CONF = 60  # words this sure, of two or more letters or digits, are text, never a door's strokes


@dataclass
class _Node:
    pos: Pt
    walls: list[tuple[str, str]]  # (wall id, "start" | "end")
    out: Pt | None = None  # free ends: unit direction pointing out of the wall
    dirs: list[Pt] = field(default_factory=list)  # every wall here: unit direction pointing out of it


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
            n.dirs.append(n.out)
    for n in nodes.values():
        if len(n.walls) != 1:
            n.out = None
    return nodes


def _side_pairs(mask: np.ndarray, nodes: dict[tuple[float, float], _Node], t: float,
                reach: float) -> list[tuple[_Node, _Node]]:
    """A gap can end at the side of another wall (a door into a corner), where no wall ends: pair each free end
    with a point inside the first wall straight ahead of it."""
    pairs = []
    for n in nodes.values():
        if n.out is None:
            continue
        left, d, hit = False, 1, None
        while d <= reach and hit is None:
            p = (n.pos[0] + n.out[0] * d, n.pos[1] + n.out[1] * d)
            if not _inside(mask, *p):
                left = True
            elif left:
                hit = p
            d += 1
        if hit is None:
            continue
        far = (hit[0] + n.out[0] * t / 2, hit[1] + n.out[1] * t / 2)
        if all(math.dist(far, m.pos) > t for m in nodes.values()):  # else an ordinary pair covers it
            pairs.append((n, _Node(far, [], None, [(-n.out[0], -n.out[1])])))
    return pairs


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


def _best_arc_at(thin: np.ndarray, h: Pt, r0: float, u: Pt, n: Pt, t: float) -> tuple[float, Pt, float]:
    """Best arc run allowing the hinge to sit on either wall face and some slack in radius: (run, hinge, radius)."""
    best = (0.0, h, r0)
    for k in np.linspace(-t / 2, t / 2, 5):
        hk = (h[0] + n[0] * k, h[1] + n[1] * k)
        for r in np.arange(0.85 * r0, 1.1 * r0 + 1, 2):
            run = _arc_run(thin, hk, r, u, n)
            if run > best[0]:
                best = (run, hk, r)
    return best


def _best_arc(thin: np.ndarray, h: Pt, r0: float, u: Pt, n: Pt, t: float) -> float:
    return _best_arc_at(thin, h, r0, u, n, t)[0]


def _swing_ink(strokes: np.ndarray, h: Pt, r: float, u: Pt, n: Pt, t: float, max_deg: float = 75) -> float:
    """Share of the inside of a door's swing (the quarter disc h + rho(cos u + sin n)) covered by strokes. Plans
    keep a door's swing clear; stair treads or a bathtub's lines that pass for an arc fill it. Leaves the wall
    band (glazing), the leaf (at max_deg and beyond) and the arc's own ring out."""
    pts = []
    for rho in np.linspace(0.2 * r, 0.8 * r, 7):
        for deg in np.arange(5, max_deg + 1, 5):
            a = math.radians(deg)
            if rho * math.sin(a) <= t / 2 + 2:
                continue
            pts.append((h[0] + rho * (math.cos(a) * u[0] + math.sin(a) * n[0]),
                        h[1] + rho * (math.cos(a) * u[1] + math.sin(a) * n[1])))
    return sum(_inside(strokes, *p) for p in pts) / len(pts) if pts else 0.0


def _leaf(thin: np.ndarray, h: Pt, L: float, u: Pt, n: Pt, t: float) -> float | None:
    """Angle (degrees from u towards n) of a straight door leaf of length ~L drawn from hinge h, or None."""
    best = None
    for k in np.linspace(-t / 2, t / 2, 5):
        hk = (h[0] + n[0] * k, h[1] + n[1] * k)
        for deg in range(LEAF_DEG[0], LEAF_DEG[1] + 1, 3):
            a = math.radians(deg)
            d = (math.cos(a) * u[0] + math.sin(a) * n[0], math.cos(a) * u[1] + math.sin(a) * n[1])
            rs = np.linspace(0.4 * L, 0.95 * L, 20)
            if all(_inside(thin, hk[0] + d[0] * r, hk[1] + d[1] * r) for r in rs):
                if best is None or abs(deg - 45) < abs(best - 45):
                    best = deg
    return best


def _glazing(ink: np.ndarray, solid: np.ndarray, fa: Pt, fb: Pt, t: float) -> tuple[int, bool]:
    """Ink running the gap's whole length inside the wall band: (how many separate lines, whether a band).

    A band as dark as the walls is a thin wall piece, not glazing."""
    L = math.dist(fa, fb)
    u = ((fb[0] - fa[0]) / L, (fb[1] - fa[1]) / L)
    n = (-u[1], u[0])
    ss = np.linspace(0.1, 0.9, max(10, int(0.8 * L)))
    lines, run, widest, prev = 0, 0, 0, False
    # Half-pixel steps: whole-pixel steps from a half-pixel start round past a 1 px line (round half to even).
    for k in np.arange(-t / 2 - 2, t / 2 + 2.25, 0.5):
        pts = [(fa[0] + u[0] * s * L + n[0] * k, fa[1] + u[1] * s * L + n[1] * k) for s in ss]
        on = np.mean([_inside(ink, *q) for q in pts]) >= 0.6
        if on and not prev:
            lines += 1
        run = run + 1 if on and np.mean([_inside(solid, *q) for q in pts]) < 0.6 else 0
        widest = max(widest, run)
        prev = on
    return lines, widest * 0.5 >= max(3, 0.25 * t)


def _window_glazing(ink: np.ndarray, solid: np.ndarray, fa: Pt, fb: Pt, t: float) -> bool:
    """Whether the gap is drawn as glazing: two or more thin lines (black plans) or a band (home.dk draws a grey
    band over half the wall)."""
    lines, band = _glazing(ink, solid, fa, fb, t)
    return lines >= 2 or band


def _glazed_split(ink: np.ndarray, solid: np.ndarray, fa: Pt, fb: Pt, t: float,
                  px_per_m: float) -> tuple[float, bool] | None:
    """Where glazing that starts at one end of the gap stops, when the rest is clear and wide enough for a door:
    (fraction of the gap from fa, whether the glazing is on fa's side). Some plans draw a door right beside a
    window with no wall between them, so the two share one gap."""
    L = math.dist(fa, fb)
    u = ((fb[0] - fa[0]) / L, (fb[1] - fa[1]) / L)
    n = (-u[1], u[0])
    ss = np.linspace(0, 1, max(10, int(L)))
    ks = np.arange(-t / 2 + 1, t / 2, 1.0)  # strictly inside the wall: counters often touch its face

    def glazed_at(s: float) -> bool:
        pts = [(fa[0] + u[0] * s * L + n[0] * k, fa[1] + u[1] * s * L + n[1] * k) for k in ks]
        return (sum(_inside(ink, *q) for q in pts) >= GLAZING_MIN_PX
                and sum(_inside(solid, *q) for q in pts) < 0.25 * t)  # else a thin wall piece

    glazed = np.array([glazed_at(s) for s in ss])
    for prof, from_a in ((glazed, True), (glazed[::-1], False)):
        end, misses = 0, 0
        for i, g in enumerate(prof):  # the glazed run from this end, bridging short breaks (mullions, noise)
            if g:
                end, misses = i + 1, 0
            else:
                misses += 1
                if misses > 3:
                    break
        frac = end / len(prof)
        hinge = math.ceil(1.5 * t / L * len(prof))  # a door leaf crosses the wall band at its hinge
        rest = prof[end:len(prof) - hinge]
        if (frac * L >= MIN_WINDOW_W * px_per_m and (1 - frac) * L >= MIN_W * px_per_m
                and rest.size and rest.mean() < 0.1):
            return (frac if from_a else 1 - frac), from_a
    return None


def _piers(solid: np.ndarray, fa: Pt, fb: Pt, t: float) -> list[tuple[float, float]]:
    """Solid runs crossing the whole wall band inside a gap, as (start, end) in pixels from fa: piers between
    windows that are too thin for the wall mask."""
    L = math.dist(fa, fb)
    u = ((fb[0] - fa[0]) / L, (fb[1] - fa[1]) / L)
    n = (-u[1], u[0])
    ks = np.arange(-t / 2 + 2, t / 2 - 1, 1.0)
    across = [np.mean([_inside(solid, fa[0] + u[0] * d + n[0] * k, fa[1] + u[1] * d + n[1] * k) for k in ks]) >= 0.8
              for d in range(int(L) + 1)]
    runs, start = [], None
    for d, on in enumerate(across + [False]):
        if on and start is None:
            start = d
        elif not on and start is not None:
            if d - start >= PIER_MIN_PX and start > 2 and d < L - 2:
                runs.append((float(start), float(d - 1)))
            start = None
    return runs


def _split_at_piers(solid: np.ndarray, c: _Cand, t: float, px_per_m: float, classify) -> list[_Cand]:
    """A window candidate as the openings its piers separate, each classified on its own (a door often sits
    beside a window, a pier between them), or as it is if a piece is no opening."""
    piers = _piers(solid, c.fa, c.fb, t)
    if not piers:
        return [c]
    L = math.dist(c.fa, c.fb)
    u = ((c.fb[0] - c.fa[0]) / L, (c.fb[1] - c.fa[1]) / L)
    at = lambda d: (c.fa[0] + u[0] * d, c.fa[1] + u[1] * d)  # noqa: E731
    cuts = [0.0] + [v for p in piers for v in p] + [L]
    pieces = [(cuts[i], cuts[i + 1]) for i in range(0, len(cuts), 2)]
    if any(e - s < MIN_WINDOW_W * px_per_m for s, e in pieces):
        return [c]
    kinds = [classify(at(s), at(e)) for s, e in pieces]
    if not all(kinds):
        return [c]
    # the bridges meet in the pier's middle, so they close the wall (the pier is not in the mask)
    mids = [(p[0] + p[1]) / 2 for p in piers]
    return [_Cand(c.a if i == 0 else at(mids[i - 1]), c.b if i == len(pieces) - 1 else at(mids[i]), at(s), at(e),
                  k[0], c.score) for i, ((s, e), k) in enumerate(zip(pieces, kinds))]


def _classify(thin: np.ndarray, ink: np.ndarray, solid: np.ndarray, fa: Pt, fb: Pt, t: float, window_ok: bool,
              door_ok: bool, leaf_ok: bool = True, strokes: np.ndarray | None = None,
              band: float | None = None) -> tuple[str, float] | None:
    """band: the thickness of the wall the gap is in, where glazing is looked for (default t)."""
    bt = band or t
    if not door_ok:
        return ("window", 0.5) if window_ok and _window_glazing(ink, solid, fa, fb, bt) else None
    L = math.dist(fa, fb)
    u = ((fb[0] - fa[0]) / L, (fb[1] - fa[1]) / L)
    best: tuple[str, float] | None = None
    for side in (1, -1):
        n = (-u[1] * side, u[0] * side)
        for h, uu in ((fa, u), (fb, (-u[0], -u[1]))):
            run, hk, r = _best_arc_at(thin, h, L, uu, n, t)
            if run >= ARC_MIN_DEG:
                if strokes is not None and _swing_ink(strokes, hk, r, uu, n, t) > SWING_MAX_INK:
                    continue  # lines through the swing (stairs, a bathtub) pass for an arc
                if best is None or run / 90 > best[1]:
                    best = ("door", run / 90)
            elif best is None and leaf_ok and run >= LEAF_ARC_MIN_DEG:
                deg = _leaf(thin, h, L, uu, n, t)
                if deg is not None and (strokes is None or
                                        _swing_ink(strokes, h, L, uu, n, t, deg - 20) <= SWING_MAX_INK):
                    best = ("door", 0.6)
        if best is None:
            ra, ha, rra = _best_arc_at(thin, fa, L / 2, u, n, t)
            rb, hb, rrb = _best_arc_at(thin, fb, L / 2, (-u[0], -u[1]), n, t)
            if min(ra, rb) >= ARC_MIN_DEG and (strokes is None or max(
                    _swing_ink(strokes, ha, rra, u, n, t),
                    _swing_ink(strokes, hb, rrb, (-u[0], -u[1]), n, t)) <= SWING_MAX_INK):
                best = ("double_door", min(ra, rb) / 90)
    if best is None and window_ok:
        lines, glazed_band = _glazing(ink, solid, fa, fb, bt)
        if lines >= 2 or glazed_band:
            best = ("window", 0.5)
        elif lines == 1:
            # One line along a gap in a straight wall: a sliding door's double arrow (Fortvej's wardrobe), or a
            # window drawn as a single line. Which one depends on the side of the house; see detect_openings.
            best = ("single_line", 0.4)
    return best


def _lines(strokes: np.ndarray, t: float) -> np.ndarray:
    """strokes without specks: pieces shorter than half a wall thickness. A pale room fill near the ink
    threshold breaks up into specks under JPEG noise, and they would fill a door's swing."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(strokes.astype(np.uint8), connectivity=8)
    keep = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) >= 0.5 * t
    keep[0] = False
    return keep[lab]


def _without_text(strokes: np.ndarray, words: list[Word]) -> np.ndarray:
    """strokes without the glyphs of words read on the plan: ink pieces lying wholly inside a word's box. A door
    arc running through a label's box reaches outside it and stays."""
    boxes = np.array([w.box for w in words if w.conf >= TEXT_MIN_CONF and sum(c.isalnum() for c in w.text) >= 2])
    if not boxes.size:
        return strokes
    n, lab, st, _ = cv2.connectedComponentsWithStats(strokes.astype(np.uint8), connectivity=8)
    x, y = st[1:, cv2.CC_STAT_LEFT, None], st[1:, cv2.CC_STAT_TOP, None]
    x1, y1 = x + st[1:, cv2.CC_STAT_WIDTH, None], y + st[1:, cv2.CC_STAT_HEIGHT, None]
    bx, by, bw, bh = (boxes[:, i] for i in range(4))
    glyph = ((x >= bx - 2) & (y >= by - 2) & (x1 <= bx + bw + 2) & (y1 <= by + bh + 2)).any(axis=1)
    keep = np.concatenate([[False], ~glyph])
    return keep[lab]


def _door_strokes(gray: np.ndarray, mask: np.ndarray, t: float,
                  words: list[Word]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(strokes, lines, thin): the thin ink door symbols are drawn in, without filled shapes and text; the same
    without specks; and strokes thickened a little, for arc tests."""
    near_wall = cv2.dilate(mask.astype(np.uint8), np.ones((int(t // 2) * 2 + 5,) * 2, np.uint8)).astype(bool)
    ink = (gray < INK) & ~mask
    # Door symbols are strokes: drop filled shapes (counters, appliances), where any line or arc would fit.
    k = max(7, round(0.6 * t))  # leaves are drawn up to ~0.4 t thick; counters are much wider
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def outside_filled(m: np.ndarray) -> np.ndarray:
        return m & ~cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk).astype(bool)

    # Pale strokes (EDC's grey arcs) count where they are not part of a pale area; a dark arc drawn over a grey
    # room fill (Mæglerhuset) is part of that area at INK, so dark strokes are found on their own.
    dark = (gray < DARK_INK) & ~mask
    strokes = _without_text((outside_filled(ink) | outside_filled(dark)) & ~near_wall, words)
    lines = _lines(strokes, t)
    thin = cv2.dilate(strokes.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return strokes, lines, thin


LEAF_SEARCH = (1.5, 16.0)  # door leaf radii looked for, in wall thicknesses: 0.15-1.0 m walls, 0.6-1.0 m leaves
LEAF_ARC_DEG = 70.0  # stricter than ARC_MIN_DEG: with no scale to bound the radius, only clear arcs count


def door_leaves(gray: np.ndarray, mask: np.ndarray, walls: list[Wall], thickness: float,
                words: list[Word] = ()) -> list[float]:
    """Door leaf widths in pixels, found without a scale, as a check on a scale read from labels: a clear
    quarter arc hinged at a free wall end, swinging clear, whose far end comes back to a wall. Only plain arc
    doors are found (not a leaf drawn at 45 degrees, nor one drawn open at 90 that the mask takes for a wall),
    and none falsely on the test plans: few, but each one sure."""
    t = thickness
    _, lines, thin = _door_strokes(gray, mask, t, words)
    found: list[tuple[Pt, float]] = []
    for node in _nodes(walls).values():
        if node.out is None:
            continue
        u = node.out
        h = _exit(mask, node.pos, (node.pos[0] + u[0] * 2 * t, node.pos[1] + u[1] * 2 * t))
        if h is None:
            continue
        for side in (1, -1):
            n = (-u[1] * side, u[0] * side)
            best = (0.0, h, 0.0)
            for r in np.arange(LEAF_SEARCH[0] * t, LEAF_SEARCH[1] * t, 2.0):
                for k in (-t / 4, 0.0, t / 4):
                    hk = (h[0] + n[0] * k, h[1] + n[1] * k)
                    run = _arc_run(thin, hk, r, u, n)
                    if run > best[0]:
                        best = (run, hk, r)
            run, hk, r = best
            if run < LEAF_ARC_DEG or _swing_ink(lines, hk, r, u, n, t) > SWING_MAX_INK:
                continue
            jamb = (hk[0] + u[0] * r, hk[1] + u[1] * r)  # the leaf closes against the far side of the gap
            if not any(_inside(mask, jamb[0] + u[0] * d, jamb[1] + u[1] * d) for d in np.arange(-t, t + 1, 1.0)):
                continue
            if all(math.dist(hk, p) > t for p, _ in found):
                found.append((hk, r))
    return [r for _, r in found]


def detect_openings(gray: np.ndarray, mask: np.ndarray, walls: list[Wall], thickness: float,
                    px_per_m: float, words: list[Word] = ()) -> tuple[list[Wall], list[Opening]]:
    """Openings in the gaps between wall ends. words: text read on the plan, which is never a door's strokes
    (a measurement beside a gap once passed for a door leaf)."""
    t = thickness
    ink = (gray < INK) & ~mask
    solid = (gray < DARK) & ~mask  # as dark as walls, but too thin to be in the mask
    strokes, lines, thin = _door_strokes(gray, mask, t, words)
    nodes = _nodes(walls)
    keys = list(nodes)
    thick = {w.id: w.thickness for w in walls}

    pairs = [(nodes[keys[i]], nodes[keys[j]]) for i in range(len(keys)) for j in range(i + 1, len(keys))]
    pairs += _side_pairs(mask, nodes, t, MAX_WINDOW_W * px_per_m + 2 * t)

    cands: list[_Cand] = []
    moved: dict[tuple[float, float], tuple[float, float]] = {}  # squared gap end -> the node it came from
    for na, nb in pairs:
        a, b, m = _squared(na, nb)
        if m is not None:
            moved[_key(a if m is na else b)] = _key(m.pos)
        d = math.dist(a, b)
        if not (MIN_W * px_per_m - 2 * t <= d <= MAX_WINDOW_W * px_per_m + 2 * t) or (na.out is None and nb.out is None):
            continue
        u = ((b[0] - a[0]) / d, (b[1] - a[1]) / d)
        # A gap lies ahead of or beside a free wall end, never back along its own wall (Thomas Nielsen: a door's
        # jamb paired with the far end of the wall beside it, slanting past the wall's whole length).
        if ((na.out is not None and na.out[0] * u[0] + na.out[1] * u[1] < -BEHIND_COS)
                or (nb.out is not None and -(nb.out[0] * u[0] + nb.out[1] * u[1]) < -BEHIND_COS)):
            continue
        fa, fb = _exit(mask, a, b), _exit(mask, b, a)
        # The anchoring wall points must sit at the opening, not further along a wall.
        if fa is None or fb is None or math.dist(a, fa) > ANCHOR_FACTOR * t or math.dist(b, fb) > ANCHOR_FACTOR * t:
            continue
        L = math.dist(fa, fb)
        if not (MIN_W * px_per_m <= L <= MAX_WINDOW_W * px_per_m) or _wall_fraction(mask, fa, fb) > 0.1:
            continue
        cos_w = math.cos(math.radians(WINDOW_ALIGN_DEG))
        # A window can start right where an inner wall meets the outer one: then the wall continuing
        # the outer wall, not a free end, is the one that points at the gap.
        window_ok = (any(o[0] * u[0] + o[1] * u[1] >= cos_w for o in na.dirs)
                     and any(-(o[0] * u[0] + o[1] * u[1]) >= cos_w for o in nb.dirs))
        # glazing spans the wall the gap is in, which may be thicker than most (outer walls)
        tw = max([t] + [thick[wid] for wid, _ in na.walls + nb.walls])
        split = _glazed_split(ink, solid, fa, fb, tw, px_per_m) if window_ok else None
        if split is not None:
            frac, window_first = split
            p = (fa[0] + (fb[0] - fa[0]) * frac, fa[1] + (fb[1] - fa[1]) * frac)
            (wa, wfa, wfb, wb), (da, dfa, dfb, db) = (((a, fa, p, p), (p, p, fb, b)) if window_first
                                                      else ((p, p, fb, b), (a, fa, p, p)))
            cands.append(_Cand(wa, wb, wfa, wfb, "window", 0.5))
            c = _classify(thin, ink, solid, dfa, dfb, t, False, True, strokes=lines)
            if c:
                cands.append(_Cand(da, db, dfa, dfb, c[0], c[1]))
            continue
        # The weaker leaf evidence only counts for a gap along a wall, or across the end of one where a wall
        # turns a corner at the hinge: a gap slanting across a room can catch some other door's leaf.
        sin_w = math.sin(math.radians(WINDOW_ALIGN_DEG))
        leaf_ok = any(abs(o[0] * u[0] + o[1] * u[1]) >= cos_w or abs(o[0] * u[0] + o[1] * u[1]) <= sin_w
                      for o in na.dirs + nb.dirs)
        # and only for a gap one leaf can close: a straight line from the end of a wider gap is some other line
        # (home-36b6d44e: a 1.9 m "door" across its Entré)
        leaf_max = DOUBLE_DOOR_MIN_W * px_per_m
        c = _classify(thin, ink, solid, fa, fb, t, window_ok, L <= MAX_DOOR_W * px_per_m, leaf_ok and L <= leaf_max,
                      lines, tw)
        if c and c[0] == "window":
            cands += _split_at_piers(solid, _Cand(a, b, fa, fb, c[0], c[1]), t, px_per_m, lambda pa, pb: _classify(
                thin, ink, solid, pa, pb, t, True, math.dist(pa, pb) <= MAX_DOOR_W * px_per_m,
                leaf_ok and math.dist(pa, pb) <= leaf_max, lines, tw))
        elif c:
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

    moves: dict[tuple[float, float], Pt] = {}
    for c in chosen:
        for p in (c.a, c.b):
            if _key(p) in moved:
                moves.setdefault(moved[_key(p)], p)
    if moves:
        walls = [replace(w, start=moves.get(_key(w.start), w.start), end=moves.get(_key(w.end), w.end))
                 for w in walls]
    by_id = {w.id: w for w in walls}
    out_walls = list(walls)
    bridges: list[Wall] = []
    for i, c in enumerate(chosen):
        # (a door beside a window ends at the point where the glazing stops, which is no wall's node)
        ends = [nodes[k] for p in (c.a, c.b) if (k := moved.get(_key(p), _key(p))) in nodes]
        th = [by_id[wid].thickness for n in ends if n.out is not None for wid, _ in n.walls]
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
        kind = c.kind
        if kind == "single_line":
            kind = "window" if ext else "door"
        if kind == "window" and not ext:
            # Lines across an inner doorway (thresholds) or a counter's edge read as glazing; inside the home
            # such an opening is a door.
            kind = "double_door" if L >= DOUBLE_DOOR_MIN_W * px_per_m else "door"
        openings.append(Opening(f"o{i}", kind, f"b{i}", mid, L, math.atan2(u[1], u[0]), ext))
    return out_walls, openings


def _squared(na: _Node, nb: _Node) -> tuple[Pt, Pt, _Node | None]:
    """Walls are almost always at 0 or 90 degrees, so a gap a few degrees off an axis is skeleton noise. Where
    one end is the free end of a wall across the gap's line (a door beside the end of a stair wall, a jamb stub),
    slide that end along its own wall onto the line through the other end, so the gap and that wall stay square.
    Returns the gap's ends and the node that moved, if any."""
    a, b = na.pos, nb.pos
    ang = math.degrees(math.atan2(abs(b[1] - a[1]), abs(b[0] - a[0])))
    axis = 1 if ang < SNAP_DEG else 0 if ang > 90 - SNAP_DEG else None  # the coordinate both ends share
    if axis is None or a[axis] == b[axis]:
        return a, b, None
    sin_s = math.sin(math.radians(SNAP_DEG))
    across = [n for n in (na, nb) if n.out is not None and n.walls and abs(n.out[1 - axis]) < sin_s]
    if len(across) != 1:
        return a, b, None
    m = across[0]
    v = (b if m is na else a)[axis]
    p = (v, m.pos[1]) if axis == 0 else (m.pos[0], v)
    return (p, b, m) if m is na else (a, p, m)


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
