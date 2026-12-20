"""Walls, doors, windows and rooms from the learned segmentation (floorplan.segment) instead of the classic
detectors. Scale, height, names and floors still come from OCR and the classic pipeline.

Walls: the model's wall, door and window pixels together form a solid wall drawn straight through its
openings, vectorised like the classic wall mask. Openings: each connected patch of door or window pixels,
laid on the wall it sits in. Rooms: the classic room closing, on that same solid mask.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from floorplan.model import Opening, Room, Wall
from floorplan.ocr import Word
from floorplan.rooms import detect_rooms
from floorplan.segment import DEFAULT_MODEL, DOOR, WALL, WINDOW, segment
from floorplan.walls import vectorize_walls

DOOR_M = (0.5, 2.2)      # a door patch's width along its wall
WINDOW_M = (0.3, 6.0)
NEAR_WALL = 1.5          # an opening's middle lies within this many wall thicknesses of its wall
MIN_PATCH = 0.15         # ignore patches smaller than this many t² (noise)


def _project(p: np.ndarray, w: Wall) -> tuple[np.ndarray, float]:
    """Positions along wall w (u, in px from its start) and distances from its line, for points p (n, 2)."""
    a, b = np.array(w.start), np.array(w.end)
    d = b - a
    L = float(np.hypot(*d)) or 1.0
    u = ((p - a) @ d) / L
    off = np.abs((p - a) @ np.array([-d[1], d[0]])) / L
    return u, off


def openings_from(seg: np.ndarray, walls: list[Wall], t: float, px_per_m: float) -> list[Opening]:
    out = []
    for kind, cls, (lo, hi) in (("door", DOOR, DOOR_M), ("window", WINDOW, WINDOW_M)):
        n, lab, stats, _ = cv2.connectedComponentsWithStats((seg == cls).astype(np.uint8), connectivity=8)
        for c in range(1, n):
            if stats[c, cv2.CC_STAT_AREA] < MIN_PATCH * t * t:
                continue
            ys, xs = np.nonzero(lab == c)
            pts = np.c_[xs, ys].astype(float)
            mid = pts.mean(0)
            best = None
            for w in walls:
                L = math.dist(w.start, w.end)
                u, off = _project(mid[None], w)
                if -t <= u[0] <= L + t and off[0] <= NEAR_WALL * t and (best is None or off[0] < best[0]):
                    best = (off[0], w)
            if best is None:
                continue
            w = best[1]
            u, _ = _project(pts, w)
            L = math.dist(w.start, w.end)
            # the outer 1 % at each end is stray pixels; widen back by what that trims off an even patch
            lo_u, hi_u = float(np.percentile(u, 1)), float(np.percentile(u, 99))
            pad = (hi_u - lo_u) * 0.01 / 0.98
            u0, u1 = max(0.0, lo_u - pad), min(L, hi_u + pad)
            width = u1 - u0
            if not lo * px_per_m <= width <= hi * px_per_m:
                continue
            s = (u0 + u1) / 2 / (L or 1.0)
            center = (w.start[0] + s * (w.end[0] - w.start[0]), w.start[1] + s * (w.end[1] - w.start[1]))
            angle = math.atan2(w.end[1] - w.start[1], w.end[0] - w.start[0])
            k = "double_door" if kind == "door" and width > 1.4 * px_per_m else kind
            out.append(Opening(f"m{len(out)}", k, w.id, center, width, angle))
    return out


def detect_learned(gray: np.ndarray, t: float, px_per_m: float, names: list[Word],
                   model_path=DEFAULT_MODEL) -> tuple[list[Wall], list[Opening], list[Room]]:
    seg = segment(gray, t, model_path)
    solid = np.isin(seg, (WALL, DOOR, WINDOW))
    solid = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    walls = vectorize_walls(solid, t)
    openings = openings_from(seg, walls, t, px_per_m)
    rooms = detect_rooms(solid, walls, names, px_per_m)
    return walls, openings, rooms
