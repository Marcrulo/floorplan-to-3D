"""The detection pipeline for one floor plan image."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from floorplan.floors import split_floors
from floorplan.image import load_gray, normalize_resolution, wall_mask
from floorplan.merge import LABEL_OFFSET_M
from floorplan.model import Label, Opening, Plan, Pt, Room, Wall
from floorplan.ocr import Word, height_under_names, parse_labels, read_words
from floorplan.openings import detect_openings, door_leaves
from floorplan.rooms import detect_rooms
from floorplan.scale import estimate_scale
from floorplan.walls import vectorize_walls

DEFAULT_HEIGHT_M = 2.5


def _detect(gray: np.ndarray, mask: np.ndarray, t: float, px_per_m: float, words: list[Word],
            names: list[Word], learned: bool = False) -> tuple[list[Wall], list[Opening], list[Room]]:
    if learned:
        from floorplan.learned import detect_learned
        return detect_learned(gray, t, px_per_m, names)
    walls, openings = detect_openings(gray, mask, vectorize_walls(mask, t), t, px_per_m, words)
    return walls, openings, detect_rooms(mask, walls, names, px_per_m, gray, t, words)


def _shifted_word(w: Word, dx: int, dy: int) -> Word:
    x, y, bw, bh = w.box
    return replace(w, box=(x + dx, y + dy, bw, bh))


def analyse(image_path: str, scale: float | None = None, height: float | None = None,
            learned: bool = False) -> tuple[Plan, np.ndarray]:
    """Detect the plan in one image: the plan in pixels, and the normalised grey image it was found in.

    learned: walls, doors, windows and rooms from the learned model (floorplan.learned; needs PyTorch and
    models/seg.pt) instead of the classic detectors. Scale, height, names and floors are read as always.

    An image with several titled floors gives one plan with every floor where the image draws it: wall and
    opening ids prefixed f1-, f2-, …, each wall at its own floor's height, and each floor's title under it.
    """
    gray, factor = normalize_resolution(load_gray(image_path))
    mask, t = wall_mask(gray)
    words = read_words(gray, mask)
    labels = parse_labels(words)
    if labels.height_m is None and height is None:
        labels.height_m = height_under_names(gray, labels.names)
    # One drawing, one scale: every floor's labels agree on it. --scale is in pixels of the original image.
    if scale:
        px_per_m = scale * factor
    else:
        leaves = door_leaves(gray, mask, vectorize_walls(mask, t), t, words)
        px_per_m = estimate_scale(mask, labels.lengths, t, labels.pairs, gray, leaves)
    floors = split_floors(mask, words, t, gray)
    if len(floors) == 1:
        walls, openings, rooms = _detect(gray, mask, t, px_per_m, words, labels.names, learned)
        wall_height = height or labels.height_m or DEFAULT_HEIGHT_M
        return Plan(walls, openings, rooms, wall_height, px_per_m, "px", str(image_path)), gray

    all_walls, all_openings, all_rooms, captions, heights = [], [], [], [], []
    for n, floor in enumerate(floors, start=1):
        x0, y0, x1, y1 = floor.box
        own = [w for w in words if x0 <= w.center[0] < x1 and y0 <= w.center[1] < y1
               and not any(w is tw for tw in floor.title_words)]
        own = [_shifted_word(w, -x0, -y0) for w in own]
        floor_labels = parse_labels(own)
        walls, openings, rooms = _detect(gray[y0:y1, x0:x1], mask[y0:y1, x0:x1], t, px_per_m, own, floor_labels.names,
                                         learned)
        if not walls:
            continue
        floor_height = height or floor_labels.height_m or labels.height_m or DEFAULT_HEIGHT_M
        heights.append(floor_height)

        def pt(p: Pt) -> Pt:
            return (p[0] + x0, p[1] + y0)

        def ref(i: str | None) -> str | None:
            return f"f{n}-{i}" if i else None

        walls = [replace(w, id=ref(w.id), start=pt(w.start), end=pt(w.end), wall_at_start=ref(w.wall_at_start),
                         wall_at_end=ref(w.wall_at_end), height=floor_height) for w in walls]
        all_walls += walls
        all_openings += [replace(o, id=ref(o.id), wall_id=ref(o.wall_id), center=pt(o.center)) for o in openings]
        all_rooms += [replace(r, polygon=[pt(p) for p in r.polygon]) for r in rooms]
        xs = [p[0] for w in walls for p in (w.start, w.end)]
        ys = [p[1] for w in walls for p in (w.start, w.end)]
        captions.append(Label(floor.title or f"Floor {n}",
                              ((min(xs) + max(xs)) / 2, max(ys) + LABEL_OFFSET_M * px_per_m)))
    wall_height = heights[0] if heights else height or labels.height_m or DEFAULT_HEIGHT_M
    return Plan(all_walls, all_openings, all_rooms, wall_height, px_per_m, "px", str(image_path), captions), gray
