"""Room floor polygons from the free space enclosed by walls."""
from __future__ import annotations

import math

import cv2
import numpy as np

from floorplan.model import Pt, Room, Wall
from floorplan.ocr import Word
from floorplan.openings import _exit, _inside, _nodes, detect_openings
from floorplan.scale import span_stops
from floorplan.walls import vectorize_walls

MIN_AREA_M2 = 1.0
DOORWAY_M = 1.2  # widest gap a wall's line is carried across to close a room: one door leaf
MIN_STUB = 1.5  # wall thicknesses: shorter pieces (arrowheads at wall faces) start no doorway


def _crosses(a: Pt, b: Pt, box: tuple[int, int, int, int]) -> bool:
    x, y, w, h = box
    return any(x <= a[0] + (b[0] - a[0]) * k / 20 <= x + w and y <= a[1] + (b[1] - a[1]) * k / 20 <= y + h
               for k in range(21))


def doorway_closers(walls: list[Wall], obstacles: np.ndarray, t: float, px_per_m: float,
                    names: list[Word] = ()) -> list[Wall]:
    """Lines across doorways no opening was found in, for closing rooms only: where a wall's line runs on past
    one of its ends (a free end, or a corner) and meets something within a door's width straight ahead. Such
    a narrow gap in a wall's line is a doorway. Never across a room's name: a doorway doesn't run through it."""
    length = {w.id: math.dist(w.start, w.end) for w in walls}
    out = []
    for n in _nodes(walls).values():
        for d, (wid, _) in zip(n.dirs, n.walls):
            if length[wid] < MIN_STUB * t or any(o[0] * d[0] + o[1] * d[1] < -0.9 for o in n.dirs if o is not d):
                continue  # too short to be a wall, or another wall carries the line on
            h = _exit(obstacles, n.pos, (n.pos[0] + d[0] * 2 * t, n.pos[1] + d[1] * 2 * t))
            if h is None:
                continue
            for k in range(1, int(DOORWAY_M * px_per_m)):
                q = (h[0] + d[0] * k, h[1] + d[1] * k)
                if _inside(obstacles, *q):
                    if not any(_crosses(n.pos, q, w.box) for w in names):
                        out.append(Wall(f"c{len(out)}", n.pos, q, 3))
                    break
    return out


def detect_rooms(mask: np.ndarray, walls: list[Wall], names: list[Word], px_per_m: float,
                 gray: np.ndarray | None = None, thickness: float | None = None,
                 words: list[Word] = ()) -> list[Room]:
    """Rooms: named free space closed by walls and openings. With the grey image and wall thickness, rooms are
    also closed by walls too thin for the wall mask (Mæglerhuset), the openings in them, and doorways no
    opening was found in. That only shapes rooms; the plan's walls and openings stay as found."""
    extra: list[Wall] = []
    if gray is not None and thickness:
        t = thickness
        mask = span_stops(gray, mask, t)
        thin, _ = detect_openings(gray, mask, vectorize_walls(mask, t), t, px_per_m, list(words))
        extra = [w for w in thin if w.id.startswith("b")] + doorway_closers(thin, mask, t, px_per_m, names)
    closed = mask.astype(np.uint8).copy()
    # Walls are already in the mask; a thin centre line is enough to close door/window bridges
    # (open passages have no wall, so they stay open) without eating into the rooms.
    for w in walls + extra:
        cv2.line(closed, tuple(map(round, w.start)), tuple(map(round, w.end)), 1, 3)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((closed == 0).astype(np.uint8), connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}

    rooms = []
    for c in range(1, n):
        if c in border or stats[c, cv2.CC_STAT_AREA] < MIN_AREA_M2 * px_per_m**2:
            continue
        inside = []
        for w in names:
            x, y = (int(round(v)) for v in w.center)
            if 0 <= y < lab.shape[0] and 0 <= x < lab.shape[1] and lab[y, x] == c:
                inside.append(w)
        if not inside:
            continue
        inside.sort(key=lambda w: (w.center[1], w.center[0]))
        contours, _ = cv2.findContours((lab == c).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        poly = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 2, True).reshape(-1, 2)
        rooms.append(Room("/".join(w.text for w in inside), [(float(x), float(y)) for x, y in poly]))
    rooms.sort(key=lambda r: min(p[1] for p in r.polygon))
    return rooms
