"""Room floor polygons from the free space enclosed by walls."""
from __future__ import annotations

import cv2
import numpy as np

from floorplan.model import Room, Wall
from floorplan.ocr import Word

MIN_AREA_M2 = 1.0


def detect_rooms(mask: np.ndarray, walls: list[Wall], names: list[Word], px_per_m: float) -> list[Room]:
    closed = mask.astype(np.uint8).copy()
    # Walls are already in the mask; a thin centre line is enough to close door/window bridges
    # (open passages have no wall, so they stay open) without eating into the rooms.
    for w in walls:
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
