"""Openings from the learned segmentation (floorplan.learned): a door or window patch laid on its wall."""
import math

import numpy as np

from floorplan.learned import openings_from
from floorplan.model import Wall
from floorplan.segment import DOOR, WALL, WINDOW

PX_PER_M = 100.0
T = 10.0


def _plan(patches):
    seg = np.zeros((300, 600), np.uint8)
    seg[95:106, 50:550] = WALL
    for cls, x0, x1 in patches:
        seg[95:106, x0:x1] = cls
    return seg, [Wall("w0", (50.0, 100.0), (550.0, 100.0), T)]


def test_door_patch_becomes_a_door_on_its_wall():
    seg, walls = _plan([(DOOR, 200, 290)])
    (o,) = openings_from(seg, walls, T, PX_PER_M)
    assert o.kind == "door" and o.wall_id == "w0"
    assert abs(o.width - 90) < 4 and abs(o.center[0] - 245) < 3 and abs(o.center[1] - 100) < 1
    assert abs(o.angle) < 1e-6


def test_window_and_door_side_by_side():
    seg, walls = _plan([(WINDOW, 100, 220), (DOOR, 300, 390)])
    kinds = sorted(o.kind for o in openings_from(seg, walls, T, PX_PER_M))
    assert kinds == ["door", "window"]


def test_too_narrow_door_and_specks_are_dropped():
    seg, walls = _plan([(DOOR, 200, 230)])          # 0.3 m: no door
    seg[250:252, 300:302] = WINDOW                    # a speck far from any wall
    assert openings_from(seg, walls, T, PX_PER_M) == []


def test_wide_door_is_a_double_door():
    seg, walls = _plan([(DOOR, 200, 360)])
    (o,) = openings_from(seg, walls, T, PX_PER_M)
    assert o.kind == "double_door" and math.isclose(o.width, 160, abs_tol=5)
