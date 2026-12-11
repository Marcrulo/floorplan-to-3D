"""The detection pipeline for one floor plan image."""
from __future__ import annotations

import numpy as np

from floorplan.image import load_gray, normalize_resolution, wall_mask
from floorplan.model import Plan
from floorplan.ocr import parse_labels, read_words
from floorplan.openings import detect_openings
from floorplan.rooms import detect_rooms
from floorplan.scale import estimate_scale
from floorplan.walls import vectorize_walls

DEFAULT_HEIGHT_M = 2.5


def analyse(image_path: str, scale: float | None = None, height: float | None = None) -> tuple[Plan, np.ndarray]:
    """Detect the plan in one image: the plan in pixels, and the normalised grey image it was found in."""
    gray, factor = normalize_resolution(load_gray(image_path))
    mask, t = wall_mask(gray)
    labels = parse_labels(read_words(gray, mask))
    # --scale is given in pixels of the original image
    px_per_m = scale * factor if scale else estimate_scale(mask, labels.lengths, t)
    walls, openings = detect_openings(gray, mask, vectorize_walls(mask, t), t, px_per_m)
    rooms = detect_rooms(mask, walls, labels.names, px_per_m)
    wall_height = height or labels.height_m or DEFAULT_HEIGHT_M
    return Plan(walls, openings, rooms, wall_height, px_per_m, "px", str(image_path)), gray
