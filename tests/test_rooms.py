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


def _two_rooms_split_by_a_thin_wall(door_px):
    """A 6 m x 3 m box at 100 px/m with 0.2 m walls, split at x = 3 m by a 5 px wall (too thin for the wall
    mask, like Mæglerhuset's) that stops door_px short of the bottom wall: a doorway with no door drawn."""
    from floorplan.ocr import Word
    gray = np.full((500, 800), 255, np.uint8)
    gray[100:120, 100:720] = gray[400:420, 100:720] = 0
    gray[100:420, 100:120] = gray[100:420, 700:720] = 0
    gray[120:400 - door_px, 408:413] = 0
    mask, t = wall_mask(gray)
    names = [Word("Stue", (240, 250, 60, 20), 95), Word("Bad", (540, 250, 50, 20), 95)]
    return gray, mask, t, names


def _outer():
    from floorplan.model import Wall
    c = [(110, 110), (710, 110), (710, 410), (110, 410)]
    return [Wall(f"w{i}", c[i], c[(i + 1) % 4], 20) for i in range(4)]


def test_thin_wall_and_its_doorway_close_rooms():
    gray, mask, t, names = _two_rooms_split_by_a_thin_wall(door_px=90)
    assert [r.name for r in detect_rooms(mask, _outer(), names, 100)] == ["Stue/Bad"]  # the mask alone: one space
    rooms = detect_rooms(mask, _outer(), names, 100, gray, t)
    assert sorted(r.name for r in rooms) == ["Bad", "Stue"]


def test_a_gap_wider_than_a_door_stays_open():  # 1.5 m: a passage between two parts of one room, not a doorway
    gray, mask, t, names = _two_rooms_split_by_a_thin_wall(door_px=150)
    assert [r.name for r in detect_rooms(mask, _outer(), names, 100, gray, t)] == ["Stue/Bad"]


def test_doorway_line_never_crosses_a_room_name():
    from floorplan.ocr import Word
    gray, mask, t, _ = _two_rooms_split_by_a_thin_wall(door_px=90)
    across = [Word("Gang", (395, 315, 30, 20), 95)]  # sits in the doorway
    rooms = detect_rooms(mask, _outer(), across, 100, gray, t)
    assert [r.name for r in rooms] == ["Gang"]
