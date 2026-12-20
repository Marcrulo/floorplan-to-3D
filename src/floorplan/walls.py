"""Wall mask -> straight wall segments with shared, joined endpoints."""
from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.morphology import skeletonize

from floorplan.model import Pt, Wall

SPUR_FACTOR = 1.0  # spurs shorter than one wall thickness are skeleton noise (jamb stubs are longer)
MERGE_FACTOR = 0.5  # nodes closer than this many thicknesses are one junction
SNAP_DEG = 12.0
GAP_FACTOR = 20.0  # openings are at most ~20 wall thicknesses wide (2.6 m / 0.15 m)
SNAP_PX = 2.0
KINK_FACTOR = 0.75  # bends deviating less than this many thicknesses from straight are skeleton noise
BLOCK_DEG = (20.0, 70.0)  # a segment this far from both axes may be the skeleton of a square block of wall
BLOCK_PARALLEL_DEG = 10.0
BLOCK_MIN_T = 2.0  # a block's diagonal measures this many wall thicknesses across (68-81 px at t = 19)
BLOCK_SOLID = 0.9  # share of the triangle between diagonal and L that must be wall to read a block

_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class _UF:
    def __init__(self) -> None:
        self.p: dict[int, int] = {}

    def find(self, a: int) -> int:
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def _trace(skel: np.ndarray) -> tuple[dict[int, Pt], list[tuple[int, int, list[Pt]]]]:
    """Skeleton -> (node positions, edges as (node_a, node_b, pixel path a..b))."""
    h, w = skel.shape
    sk = skel.astype(np.uint8)
    nbcount = cv2.filter2D(sk, -1, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.float32), borderType=cv2.BORDER_CONSTANT)
    nodepx = (sk == 1) & (nbcount != 2)
    _, lab = cv2.connectedComponents(cv2.dilate(nodepx.astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
    node_of = np.where(nodepx, lab, 0).astype(np.int64)

    def nbrs(y: int, x: int):
        for dy, dx in _NB:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and sk[yy, xx]:
                yield yy, xx

    visited = np.zeros((h, w), bool)
    edges: list[tuple[int, int, list[Pt]]] = []

    def walk(start: tuple[int, int], first: tuple[int, int]) -> None:
        na = int(node_of[start])
        path = [start, first]
        visited[first] = True
        prev, cur = start, first
        while True:
            end = None
            for q in nbrs(*cur):
                if q != prev and node_of[q] and (node_of[q] != na or len(path) > 3):
                    end = q
                    break
            if end is not None:
                path.append(end)
                edges.append((na, int(node_of[end]), [(float(x), float(y)) for y, x in path]))
                return
            nxt = next((q for q in nbrs(*cur) if q != prev and not visited[q] and not node_of[q]), None)
            if nxt is None:  # dead end without a node pixel (should not happen); keep what we have
                edges.append((na, na, [(float(x), float(y)) for y, x in path]))
                return
            visited[nxt] = True
            path.append(nxt)
            prev, cur = cur, nxt

    for y, x in zip(*np.nonzero(nodepx)):
        for q in list(nbrs(y, x)):
            if not node_of[q] and not visited[q]:
                walk((y, x), q)

    # Closed loops without any junction (e.g. a plain rectangle): seed an artificial node.
    next_label = int(node_of.max()) + 1
    for y, x in zip(*np.nonzero((sk == 1) & ~visited & ~nodepx)):
        if visited[y, x]:
            continue
        node_of[y, x] = next_label
        nodepx[y, x] = True
        visited[y, x] = True
        for q in list(nbrs(y, x)):
            if not node_of[q] and not visited[q]:
                walk((y, x), q)
                break
        next_label += 1

    pos: dict[int, Pt] = {}
    for label in np.unique(node_of[nodepx]):
        ys, xs = np.nonzero(node_of == label)
        pos[int(label)] = (float(xs.mean()), float(ys.mean()))
    return pos, edges


def _prune_spurs(edges: list[tuple[int, int, list[Pt]]], min_len: float) -> list[tuple[int, int, list[Pt]]]:
    while True:
        deg: dict[int, int] = {}
        for a, b, _ in edges:
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        spurs = [e for e in edges if e[0] != e[1] and len(e[2]) < min_len
                 and ((deg[e[0]] == 1 and deg[e[1]] >= 3) or (deg[e[1]] == 1 and deg[e[0]] >= 3))]
        if not spurs:
            return edges
        edges = [e for e in edges if e not in spurs]


def _angle_deg(p: Pt, q: Pt) -> float:
    return math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))


def _deviation(p: list[float], a: list[float], b: list[float]) -> float:
    """Distance of p from the line through a and b."""
    L = math.dist(a, b)
    if L == 0:
        return math.dist(p, a)
    return abs((b[0] - a[0]) * (a[1] - p[1]) - (a[0] - p[0]) * (b[1] - a[1])) / L


def _thickness(mask: np.ndarray, p: Pt, q: Pt, t: float) -> float:
    """Median wall width measured across the wall, away from its ends."""
    L = math.dist(p, q)
    if L < 1:
        return t
    ux, uy = (q[0] - p[0]) / L, (q[1] - p[1]) / L
    nx, ny = -uy, ux
    h, w = mask.shape

    def inside(x: float, y: float) -> bool:
        xi, yi = int(round(x)), int(round(y))
        return 0 <= yi < h and 0 <= xi < w and bool(mask[yi, xi])

    widths = []
    for i in range(int(L) + 1):
        if i < t or L - i < t:
            continue
        cx, cy = p[0] + ux * i, p[1] + uy * i
        if not inside(cx, cy):
            continue
        up = next((k for k in range(1, int(4 * t)) if not inside(cx + nx * k, cy + ny * k)), None)
        dn = next((k for k in range(1, int(4 * t)) if not inside(cx - nx * k, cy - ny * k)), None)
        if up is not None and dn is not None:
            widths.append(up + dn - 1)
    return float(np.median(widths)) if widths else t


def _inside(mask: np.ndarray, x: float, y: float) -> bool:
    xi, yi = int(round(x)), int(round(y))
    return 0 <= yi < mask.shape[0] and 0 <= xi < mask.shape[1] and bool(mask[yi, xi])


def _solid(mask: np.ndarray, p: list[float], e: list[float], q: list[float]) -> float:
    """Share of the triangle p, e, q that is wall."""
    pts = [(p[0] * (1 - i - j) + e[0] * i + q[0] * j, p[1] * (1 - i - j) + e[1] * i + q[1] * j)
           for i in np.linspace(0, 1, 11) for j in np.linspace(0, 1, 11) if i + j <= 1]
    return sum(_inside(mask, x, y) for x, y in pts) / len(pts)


def _square_blocks(mask: np.ndarray, nodes: dict[int, list[float]], segs: list[tuple[int, int]],
                  t: float) -> list[tuple[int, int]]:
    """A square block of wall at a corner (home.dk's pillars beside a window) skeletonises to a fat diagonal,
    and the window beside it then lines up with no wall. Where the block fills the triangle between the diagonal
    and an L through its corner that continues a neighbouring wall, the diagonal becomes that L. A real slanted
    wall leaves that triangle as room."""
    inc: dict[int, list[tuple[int, int]]] = {}
    for sg in segs:
        inc.setdefault(sg[0], []).append(sg)
        inc.setdefault(sg[1], []).append(sg)

    def parallel(n: int, s: tuple[int, int], e: list[float]) -> bool:
        """Whether the leg from node n to e continues one of n's other walls."""
        for o in inc[n]:
            if o == s:
                continue
            m = o[1] if o[0] == n else o[0]
            d = abs(_angle_deg(nodes[n], nodes[m]) - _angle_deg(nodes[n], e)) % 180
            if min(d, 180 - d) < BLOCK_PARALLEL_DEG:
                return True
        return False

    out = []
    for s in segs:
        a, b = s
        p, q = nodes[a], nodes[b]
        ang = abs(_angle_deg(p, q)) % 90
        if not BLOCK_DEG[0] <= ang <= BLOCK_DEG[1] or _thickness(mask, tuple(p), tuple(q), t) < BLOCK_MIN_T * t:
            out.append(s)
            continue
        best, best_score = None, 0
        for e in ([q[0], p[1]], [p[0], q[1]]):
            score = parallel(a, s, e) + parallel(b, s, e)
            if score > best_score and _solid(mask, p, e, q) >= BLOCK_SOLID:
                best, best_score = e, score
        if best is None:
            out.append(s)
            continue
        k = max(nodes) + 1
        nodes[k] = best
        out += [tuple(sorted((a, k))), tuple(sorted((k, b)))]
    return out


def _close_tjunctions(nodes: dict[int, list[float]], segs: list[tuple[int, int]], t: float) -> None:
    """Pull a free wall end that stops just short of another wall onto it, closing the gap a room
    would otherwise leak through. Only gaps narrower than a door (< ~1.2 wall thicknesses) are
    closed, so no real opening is ever walled off; a doorway gap is many thicknesses wide."""
    inc: dict[int, list[tuple[int, int]]] = {}
    for s in segs:
        inc.setdefault(s[0], []).append(s)
        inc.setdefault(s[1], []).append(s)
    for n, ss in inc.items():
        if len(ss) != 1:
            continue
        p = nodes[n]
        best, best_d = None, 1.2 * t  # close only gaps narrower than a door
        for a, b in segs:
            if a == n or b == n:
                continue
            pa, pb = nodes[a], nodes[b]
            L2 = (pb[0] - pa[0]) ** 2 + (pb[1] - pa[1]) ** 2
            if L2 == 0:
                continue
            u = ((p[0] - pa[0]) * (pb[0] - pa[0]) + (p[1] - pa[1]) * (pb[1] - pa[1])) / L2
            if not 0.1 < u < 0.9:  # must T into the body of the other wall, not past its ends
                continue
            fx, fy = pa[0] + u * (pb[0] - pa[0]), pa[1] + u * (pb[1] - pa[1])
            d = math.hypot(p[0] - fx, p[1] - fy)
            if 0.3 * t < d < best_d:  # a real near-miss, not already touching
                best, best_d = (fx, fy), d
        if best is not None:
            nodes[n] = [best[0], best[1]]


def vectorize_walls(mask: np.ndarray, thickness: float) -> list[Wall]:
    t = thickness
    skel = skeletonize(mask.astype(bool))
    pos, edges = _trace(skel)
    edges = _prune_spurs(edges, SPUR_FACTOR * t)

    # Polyline simplification: every polyline segment becomes a wall between two nodes.
    nodes: dict[int, list[float]] = {k: list(v) for k, v in pos.items()}
    next_id = max(nodes, default=0) + 1
    segs: list[tuple[int, int]] = []
    # skeleton pixels under each segment: where most of a wall runs, which its two ends need not show (a block
    # of wall at a corner pulls the skeleton's end aside)
    pix: dict[tuple[int, int], list[Pt]] = {}
    eps = max(2.0, t / 4)
    for a, b, path in edges:
        approx = cv2.approxPolyDP(np.array(path, np.float32).reshape(-1, 1, 2), eps, False).reshape(-1, 2)
        chain, cut = [a], [0]
        for x, y in approx[1:-1]:
            nodes[next_id] = [float(x), float(y)]
            chain.append(next_id)
            cut.append(next(i for i in range(cut[-1], len(path)) if path[i] == (float(x), float(y))))
            next_id += 1
        chain.append(b)
        cut.append(len(path) - 1)
        for i in range(len(chain) - 1):
            segs.append((chain[i], chain[i + 1]))
            pix.setdefault(tuple(sorted((chain[i], chain[i + 1]))), []).extend(path[cut[i]:cut[i + 1] + 1])

    # Merge nodes closer than one wall thickness (corner forks, skeleton jitter).
    uf = _UF()
    ids = list(nodes)
    pts = np.array([nodes[i] for i in ids]) if ids else np.zeros((0, 2))
    for i in range(len(ids)):
        d = np.hypot(*(pts[i + 1:] - pts[i]).T) if i + 1 < len(ids) else np.array([])
        for j in np.nonzero(d < MERGE_FACTOR * t)[0]:
            uf.union(ids[i], ids[i + 1 + j])
    groups: dict[int, list[int]] = {}
    for i in ids:
        groups.setdefault(uf.find(i), []).append(i)
    nodes = {r: [float(np.mean([nodes[i][0] for i in g])), float(np.mean([nodes[i][1] for i in g]))] for r, g in groups.items()}
    segs = list({tuple(sorted((uf.find(a), uf.find(b)))) for a, b in segs if uf.find(a) != uf.find(b)})
    merged: dict[tuple[int, int], list[Pt]] = {}
    for (a, b), ps in pix.items():
        if uf.find(a) != uf.find(b):
            merged.setdefault(tuple(sorted((uf.find(a), uf.find(b)))), []).extend(ps)
    pix = merged

    def snap() -> None:
        for axis in (1, 0):  # 1: horizontal walls share y; 0: vertical walls share x
            suf = _UF()
            aligned = []
            for a, b in segs:
                p, q = nodes[a], nodes[b]
                ang = abs(_angle_deg(p, q)) % 180
                off = abs(q[axis] - p[axis])
                along = ang if axis == 1 else abs(ang - 90)
                if min(along, 180 - along) < SNAP_DEG or off <= SNAP_PX:
                    suf.union(a, b)
                    aligned.append((a, b))
            # Free ends facing each other across an opening on (almost) the same line share it too.
            inc: dict[int, list[tuple[int, int]]] = {}
            for sg in segs:
                inc.setdefault(sg[0], []).append(sg)
                inc.setdefault(sg[1], []).append(sg)
            free = [n for n, ss in inc.items() if len(ss) == 1 and n in suf.p]
            other = 1 - axis
            for i, n1 in enumerate(free):
                for n2 in free[i + 1:]:
                    p1, p2 = nodes[n1], nodes[n2]
                    if abs(p1[axis] - p2[axis]) > 0.5 * t or abs(p1[other] - p2[other]) > GAP_FACTOR * t:
                        continue
                    o1 = nodes[next(x for x in inc[n1][0] if x != n1)]
                    o2 = nodes[next(x for x in inc[n2][0] if x != n2)]
                    # each wall must point from its far end towards the other free end
                    if (p1[other] - o1[other]) * (p2[other] - p1[other]) > 0 and (p2[other] - o2[other]) * (p1[other] - p2[other]) > 0:
                        suf.union(n1, n2)
            gs: dict[int, list[int]] = {}
            for n in suf.p:
                gs.setdefault(suf.find(n), []).append(n)
            # a line's position: the median of its walls' skeleton pixels, or of its nodes where no wall has any
            vals: dict[int, list[float]] = {}
            for sg in aligned:
                vals.setdefault(suf.find(sg[0]), []).extend(q[axis] for q in pix.get(sg, ()))
            for r, g in gs.items():
                v = float(np.median(vals.get(r) or [nodes[n][axis] for n in g]))
                for n in g:
                    nodes[n][axis] = v

    def dissolve(tol: float) -> None:
        """Remove degree-2 nodes lying within `tol` px of the line through their neighbours."""
        nonlocal segs
        changed = True
        while changed:
            changed = False
            inc: dict[int, list[tuple[int, int]]] = {}
            for sg in segs:
                inc.setdefault(sg[0], []).append(sg)
                inc.setdefault(sg[1], []).append(sg)
            for n, ss in inc.items():
                if len(ss) != 2:
                    continue
                (a1, b1), (a2, b2) = ss
                o1 = b1 if a1 == n else a1
                o2 = b2 if a2 == n else a2
                if o1 == o2:
                    continue
                if _deviation(nodes[n], nodes[o1], nodes[o2]) <= tol:
                    segs = [sg for sg in segs if sg not in ss] + [tuple(sorted((o1, o2)))]
                    pix[tuple(sorted((o1, o2)))] = pix.pop(ss[0], []) + pix.pop(ss[1], [])
                    changed = True
                    break

    dissolve(KINK_FACTOR * t)
    snap()
    dissolve(0.5)
    blocks = len(segs)
    segs = _square_blocks(mask, nodes, segs, t)
    if len(segs) > blocks:  # an L's free leg lines up with the wall end across its gap
        snap()
    _close_tjunctions(nodes, segs, t)

    thick = {s: _thickness(mask, tuple(nodes[s[0]]), tuple(nodes[s[1]]), t) for s in segs}

    deg: dict[int, list[tuple[int, int]]] = {}
    for s in segs:
        deg.setdefault(s[0], []).append(s)
        deg.setdefault(s[1], []).append(s)

    def endpoint(s: tuple[int, int], n: int) -> Pt:
        p = nodes[n]
        if len(deg[n]) != 1:
            return (p[0], p[1])
        o = nodes[s[1] if s[0] == n else s[0]]
        L = math.dist(p, o) or 1.0
        ux, uy = (p[0] - o[0]) / L, (p[1] - o[1]) / L
        # free end: extend from the skeleton end to the wall face, which is half a wall away, or nearer where
        # the wall is a block measured across its long side
        face = next((k for k in range(int(thick[s] / 2) + 1) if not _inside(mask, p[0] + ux * k, p[1] + uy * k)), None)
        e = thick[s] / 2 if face is None else max(face - 0.5, 0.0)
        return (p[0] + ux * e, p[1] + uy * e)

    segs.sort(key=lambda s: (min(nodes[s[0]][1], nodes[s[1]][1]), min(nodes[s[0]][0], nodes[s[1]][0])))
    wid = {s: f"w{i}" for i, s in enumerate(segs)}
    walls = []
    for s in segs:
        a, b = s
        other = lambda n: next((wid[o] for o in deg[n] if o != s), None) if len(deg[n]) == 2 else None  # noqa: E731
        walls.append(Wall(wid[s], endpoint(s, a), endpoint(s, b), thick[s], other(a), other(b)))
    return walls
