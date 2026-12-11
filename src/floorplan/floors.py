"""Several floors drawn in one image: find each floor's title, and the white space between the floors."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from floorplan.ocr import Word, read_line

FLOOR_RE = re.compile(r"^(stueplan|stueetage|stue|kælder|kælderplan|kælderetage|underetage|tagetage|loft|loftsplan|"
                      r"førstesal|\d+\.\s?(sal|etage))$", re.IGNORECASE)
NUMBER_RE = re.compile(r"^\d+\.?$")
LINE_RE = re.compile(r"(\d+)\s*\.?\s*(sal|etage)\b", re.IGNORECASE)
# Also room names. A title outside the floors sees out on at least two sides (only one for a title above the
# middle of three floors side by side, but that is never one of these words).
ROOM_WORDS = {"stue", "kælder", "loft"}
STOREY_WORDS = {"sal", "etage"}  # "1. sal" is often read as the two words "1" and "sal"
MIN_GAP_T = 3  # a cut between floors needs a wall-free band this many wall thicknesses wide


@dataclass
class Floor:
    title: str | None
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in image pixels
    title_words: list[Word] = field(default_factory=list)


def _hit(mask: np.ndarray, x: int, y: int, dx: int, dy: int) -> int | None:
    """Distance from (x, y) to the first wall pixel in direction (dx, dy); None if there is none."""
    h, w = mask.shape
    if not (0 <= x < w and 0 <= y < h):
        return None
    line = mask[y:, x] if dy > 0 else mask[y::-1, x] if dy < 0 else mask[y, x:] if dx > 0 else mask[y, x::-1]
    i = int(np.argmax(line))
    return i if line[i] else None


def _candidates(words: list[Word], gray: np.ndarray | None) -> list[tuple[str, tuple[int, int, int, int], list[Word]]]:
    """Floor words as (text, box, words it was read from), joining "1" + "sal" into "1. sal".

    When the page-wide OCR misses the number before "sal", the line is read again on its own (with gray).
    """
    found = []
    for w in words:
        if w.text.lower() in STOREY_WORDS:
            x, y, bw, bh = w.box
            nums = [o for o in words if NUMBER_RE.match(o.text) and abs(o.center[1] - w.center[1]) < bh
                    and o.box[0] + o.box[2] <= x + 2 and x - (o.box[0] + o.box[2]) <= 2 * bh]
            if nums:
                n = max(nums, key=lambda o: o.box[0])
                x0, y0 = min(x, n.box[0]), min(y, n.box[1])
                x1, y1 = max(x + bw, n.box[0] + n.box[2]), max(y + bh, n.box[1] + n.box[3])
                found.append((f"{n.text.rstrip('.')}. {w.text}", (x0, y0, x1, y1), [n, w]))
            elif gray is not None and (m := LINE_RE.search(read_line(gray, (x - 3 * bh, y, x + bw, y + bh)))):
                found.append((f"{m.group(1)}. {w.text}", (x, y, x + bw, y + bh), [w]))
        elif FLOOR_RE.match(w.text):
            x, y, bw, bh = w.box
            found.append((w.text, (x, y, x + bw, y + bh), [w]))
    return found


def _open_sides(mask: np.ndarray, box: tuple[int, int, int, int]) -> int:
    """In how many directions rays from the box's start, middle and end all leave the image without a wall."""
    x0, y0, x1, y1 = box
    xs, ys = (x0, (x0 + x1) // 2, x1 - 1), (y0, (y0 + y1) // 2, y1 - 1)
    sides = 0
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        starts = [(x0 if dx < 0 else x1 - 1, y) for y in ys] if dx else [(x, y0 if dy < 0 else y1 - 1) for x in xs]
        sides += all(_hit(mask, x, y, dx, dy) is None for x, y in starts)
    return sides


def _nearest(mask: np.ndarray, box: tuple[int, int, int, int], dy: int) -> tuple[int, int] | None:
    """The nearest wall pixel straight above (dy=-1) or below (dy=1) the box."""
    x0, y0, x1, y1 = box
    y = y1 - 1 if dy > 0 else y0
    hits = [(d, x) for x in np.linspace(x0, x1 - 1, 7).astype(int) if (d := _hit(mask, int(x), y, 0, dy)) is not None]
    if not hits:
        return None
    d, x = min(hits)
    return int(x), y + dy * d


def _cut(mask: np.ndarray, box: tuple[int, int, int, int], anchors: list[tuple[tuple[int, int], int]],
         min_gap: float) -> list[tuple[tuple[int, int, int, int], list[int]]]:
    """Split box at the widest wall-free band with an anchor on each side, recursively. anchors: (point, title)."""
    if len(anchors) < 2:
        return [(box, [i for _, i in anchors])]
    x0, y0, x1, y1 = box
    sub = mask[y0:y1, x0:x1]
    best = None
    for axis, offset in ((0, x0), (1, y0)):  # axis 0: a vertical cut at some x; 1: a horizontal cut at some y
        filled = np.flatnonzero(sub.any(axis=axis))
        for i in np.flatnonzero(np.diff(filled) > min_gap):
            width = filled[i + 1] - filled[i]
            at = offset + (filled[i] + filled[i + 1]) // 2
            before = sum(p[axis] < at for p, _ in anchors)
            if 0 < before < len(anchors) and (best is None or width > best[0]):
                best = (width, axis, at)
    if best is None:
        return [(box, [i for _, i in anchors])]
    _, axis, at = best
    first, second = ((x0, y0, at, y1), (at, y0, x1, y1)) if axis == 0 else ((x0, y0, x1, at), (x0, at, x1, y1))
    return (_cut(mask, first, [a for a in anchors if a[0][axis] < at], min_gap)
            + _cut(mask, second, [a for a in anchors if a[0][axis] >= at], min_gap))


def split_floors(mask: np.ndarray, words: list[Word], t: float, gray: np.ndarray | None = None) -> list[Floor]:
    """The floors drawn in the image, each with its title; one untitled floor (the whole image) if there is no split.

    gray, if given, lets a title whose number the page-wide OCR missed be read again.
    """
    h, w = mask.shape
    whole = [Floor(None, (0, 0, w, h))]
    titles = [c for c in _candidates(words, gray) if _open_sides(mask, c[1]) >= (2 if c[0].lower() in ROOM_WORDS else 1)]
    if len(titles) < 2:
        return whole
    # One plan puts every title on the same side of its floor: vote, leaning by how much nearer each wall is.
    far = math.hypot(h, w)
    lean = 0.0
    for _, box, _ in titles:
        up, down = _nearest(mask, box, -1), _nearest(mask, box, 1)
        d_up = box[1] - up[1] if up else far
        d_down = down[1] - box[3] if down else far
        lean += math.log(max(d_up, 1) / max(d_down, 1))
    side = 1 if lean >= 0 else -1  # 1: titles above their floors
    anchors = []
    for i, (_, box, _) in enumerate(titles):
        if (p := _nearest(mask, box, side) or _nearest(mask, box, -side)) is not None:
            anchors.append((p, i))
    leaves = _cut(mask, (0, 0, w, h), anchors, MIN_GAP_T * t)
    if len(leaves) < 2:
        return whole
    floors = []
    for box, idx in leaves:
        # A room called Stue can see out through a door and a window and pass as a title; it then shares its
        # floor with the real title, which wins.
        i = min(idx, key=lambda i: (titles[i][0].lower() in ROOM_WORDS, i))
        floors.append(Floor(titles[i][0], tuple(int(v) for v in box), titles[i][2]))
    return floors
