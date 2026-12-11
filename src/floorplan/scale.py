"""Pixels-per-metre from the plan's own metre labels."""
from __future__ import annotations

import statistics

import numpy as np

from floorplan.ocr import Word

AGREEMENT = 0.05
# Plausible thickness of the plan's typical wall. A label beside a window or door gap can measure through
# the gap to a far wall; the scale that span gives would make the walls implausibly thin.
WALL_M = (0.10, 0.60)


class ScaleError(Exception):
    pass


def _ray(mask: np.ndarray, x: int, y: int, dx: int, dy: int) -> int | None:
    """Distance from (x, y) to the first wall pixel in direction (dx, dy); None if the ray leaves the image."""
    h, w = mask.shape
    d = 0
    while True:
        d += 1
        cx, cy = x + dx * d, y + dy * d
        if not (0 <= cx < w and 0 <= cy < h):
            return None
        if mask[cy, cx]:
            return d


def estimate_scale(mask: np.ndarray, lengths: list[tuple[float, Word]], t: float) -> float:
    """Pixels per metre from metre labels, given the mask and its typical wall thickness t in px."""
    lo, hi = t / WALL_M[1], t / WALL_M[0]
    candidates = []
    for value, word in lengths:
        if value <= 0:
            continue
        x, y = (int(round(c)) for c in word.center)
        if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]) or mask[y, x]:
            continue
        dl, dr, du, dd = (_ray(mask, x, y, dx, dy) for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)))
        # A label sits beside the wall it measures along: nearest wall horizontal -> horizontal span.
        # A ray that escapes the image went out through an opening (window/door) in that nearby
        # wall, so it counts as nearest for choosing the axis.
        near = lambda d: 0 if d is None else d  # noqa: E731
        horizontal = min(near(du), near(dd)) <= min(near(dl), near(dr))
        a, b = (dl, dr) if horizontal else (du, dd)
        if a is None or b is None:
            continue
        c = (a + b - 1) / value
        if lo <= c <= hi:
            candidates.append(c)
    if candidates:
        # The largest group that agrees, not the median: wrong spans can outnumber the right ones and pull
        # the median between groups. Ties go to the candidate nearer the median.
        med = statistics.median(candidates)
        m = max(candidates, key=lambda c: (sum(abs(o - c) <= AGREEMENT * c for o in candidates), -abs(c - med)))
        kept = [c for c in candidates if abs(c - m) <= AGREEMENT * m]
        if len(kept) >= 2:
            return float(sum(kept) / len(kept))
    raise ScaleError("Could not determine scale from the plan's labels; pass --scale <pixels per metre>")
