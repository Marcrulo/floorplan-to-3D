import pytest
from dataclasses import replace

import cv2
import numpy as np

from floorplan.image import load_gray, wall_mask
from floorplan.ocr import parse_labels, read_words
from floorplan.openings import detect_openings
from floorplan.rooms import detect_rooms
from floorplan.walls import vectorize_walls
from synth import BOX_PLAN, render, word_at


def _walls(plan):
    g = cv2.cvtColor(render(plan), cv2.COLOR_BGR2GRAY)
    mask, t = wall_mask(g)
    walls, _ = detect_openings(g, mask, vectorize_walls(mask, t), t, plan.px_per_m)
    return mask, walls


def test_box_rooms_named():
    mask, walls = _walls(BOX_PLAN)
    rooms = detect_rooms(mask, walls, [word_at(BOX_PLAN, (1.7, 2.0), "Stue"), word_at(BOX_PLAN, (4.7, 2.0), "Køkken")], 100)
    assert sorted(r.name for r in rooms) == ["Køkken", "Stue"]
    stue = next(r for r in rooms if r.name == "Stue")
    area = abs(cv2.contourArea(np.array(stue.polygon, np.float32))) / 100**2
    assert abs(area - 3.35 * 3.85) < 0.3


def test_open_plan_merges_names_and_unnamed_dropped():
    plan = replace(BOX_PLAN, walls=BOX_PLAN.walls[:4], doors=[], labels=[])
    mask, walls = _walls(plan)
    rooms = detect_rooms(mask, walls, [word_at(plan, (4.7, 1.0), "Køkken"), word_at(plan, (1.7, 3.0), "Stue")], 100)
    assert [r.name for r in rooms] == ["Køkken/Stue"]
    assert detect_rooms(mask, walls, [], 100) == []


@pytest.mark.reference
def test_reference_rooms():
    g = load_gray("tests/fixtures/edc_stueplan.png")
    mask, t = wall_mask(g)
    walls, _ = detect_openings(g, mask, vectorize_walls(mask, t), t, 130.5)
    rooms = detect_rooms(mask, walls, parse_labels(read_words(g, mask)).names, 130.5)
    assert sorted(r.name for r in rooms) == sorted(["Køkken/Stue", "Bad", "Entre"])
