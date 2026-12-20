"""Pixels-per-metre from the plan's own metre labels."""
from __future__ import annotations

import statistics

import cv2
import numpy as np

from floorplan.ocr import Word

AGREEMENT = 0.05
# Plausible thickness of the plan's typical wall. A label beside a window or door gap can measure through
# the gap to a far wall; the scale that span gives would make the walls implausibly thin.
WALL_M = (0.10, 0.60)
DOOR_M = (0.6, 1.1)  # a door leaf, in metres, with room for a leaf measured to a wall face


INK = 100  # darker than this is drawn ink
STROKE = 0.2  # a stroke at least this many wall thicknesses wide can end a span (thin walls); hairlines can't
STROKE_LEN = 1.5  # ... if it runs at least this many wall thicknesses (not a glyph of a label)


class ScaleError(Exception):
    pass


def span_stops(gray: np.ndarray, mask: np.ndarray, t: float) -> np.ndarray:
    """Where a label's span ends: the wall mask, plus solid dark strokes too thin for the mask (thin interior
    walls, Mæglerhuset) but thicker than door leaves, furniture and dimension hairlines. Text is left out."""
    k = max(3, round(STROKE * t))
    solid = cv2.morphologyEx((gray < INK).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(solid)
    long = np.zeros(n, bool)
    long[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= STROKE_LEN * t
    return (mask > 0) | long[lab]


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


def _pair_candidates(mask: np.ndarray, pairs: list[tuple[float, float, Word]], lo: float, hi: float) -> list[float]:
    """Scales from room sizes written in the room, measured across and along through the label.

    The first number is usually across (left-right). When both directions agree, in that order or the other,
    both count. Otherwise a ray may have left through a door, so each direction that found walls on both
    sides counts on its own, in the stated order, like any single label.
    """
    out = []
    for a, b, word in pairs:
        x, y = (int(round(c)) for c in word.center)
        if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]) or mask[y, x] or a <= 0 or b <= 0:
            continue
        l, r, u, d = (_ray(mask, x, y, dx, dy) for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)))
        across = l + r - 1 if l is not None and r is not None else None
        along = u + d - 1 if u is not None and d is not None else None
        if across is not None and along is not None:
            agreed = [(across / p, along / q) for p, q in ((a, b), (b, a))
                      if abs(across / p - along / q) <= AGREEMENT * min(across / p, along / q)]
            if agreed:
                out += [c for c in agreed[0] if lo <= c <= hi]
                continue
        out += [c for c in (across and across / a, along and along / b) if c and lo <= c <= hi]
    return out


def _candidates(mask: np.ndarray, lengths: list[tuple[float, Word]], t: float,
                pairs: list[tuple[float, float, Word]], gray: np.ndarray | None) -> list[float]:
    """One pixels-per-metre candidate per label span that gives the walls a plausible thickness."""
    lo, hi = t / WALL_M[1], t / WALL_M[0]
    if gray is not None:
        mask = span_stops(gray, mask, t)
    candidates = _pair_candidates(mask, list(pairs), lo, hi)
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
        # Text written up the page measures up the page.
        horizontal = not word.vertical and min(near(du), near(dd)) <= min(near(dl), near(dr))
        a, b = (dl, dr) if horizontal else (du, dd)
        if a is None or b is None:
            continue
        c = (a + b - 1) / value
        if lo <= c <= hi:
            candidates.append(c)
    return candidates


def estimate_scale(mask: np.ndarray, lengths: list[tuple[float, Word]], t: float,
                   pairs: list[tuple[float, float, Word]] = (), gray: np.ndarray | None = None,
                   leaves: list[float] = ()) -> float:
    """Pixels per metre from metre labels and room sizes, given the mask and its typical wall thickness t in px.
    With the grey image, spans also end at thin walls the mask leaves out. leaves: door leaf widths in px, found
    without a scale (openings.door_leaves), which a scale must make door-sized.

    A wrong scale is worse than none (the user can pass --scale, but can't see that a model is half size), so
    it refuses when the doors contradict every group of labels, or when two groups are equally well supported."""
    candidates = _candidates(mask, lengths, t, list(pairs), gray)
    while candidates:
        # The largest group that agrees, not the median: wrong spans can outnumber the right ones and pull
        # the median between groups. Ties go to the candidate nearer the median.
        med = statistics.median(candidates)
        support = lambda c: sum(abs(o - c) <= AGREEMENT * c for o in candidates)  # noqa: E731
        m = max(candidates, key=lambda c: (support(c), -abs(c - med)))
        kept = [c for c in candidates if abs(c - m) <= AGREEMENT * m]
        if len(kept) < 2:
            break
        scale = float(sum(kept) / len(kept))
        if len(leaves) >= 2 and not DOOR_M[0] <= statistics.median(leaves) / scale <= DOOR_M[1]:
            candidates = [c for c in candidates if abs(c - m) > AGREEMENT * m]  # the doors say no: next group
            continue
        rivals = [c for c in candidates if abs(c - m) > 2 * AGREEMENT * m]
        if any(support(c) >= len(kept) for c in rivals):
            raise ScaleError("The plan's labels give two different scales; pass --scale <pixels per metre>")
        return scale
    raise ScaleError("Could not determine scale from the plan's labels; pass --scale <pixels per metre>")
