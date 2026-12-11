import pytest
from dataclasses import replace

import cv2

from floorplan.image import load_gray, wall_mask
from floorplan.openings import detect_openings
from floorplan.walls import vectorize_walls
from synth import BOX_PLAN, render


def _detect(plan):
    g = cv2.cvtColor(render(plan), cv2.COLOR_BGR2GRAY)
    mask, t = wall_mask(g)
    return detect_openings(g, mask, vectorize_walls(mask, t), t, plan.px_per_m)


def test_box_plan_openings():
    walls, ops = _detect(BOX_PLAN)
    assert sorted(o.kind for o in ops) == ["door", "double_door", "window"]
    by = {o.kind: o for o in ops}
    assert abs(by["window"].width / 100 - 1.2) < 0.1
    assert abs(by["double_door"].width / 100 - 1.6) < 0.1
    assert abs(by["door"].width / 100 - 0.9) < 0.1
    assert by["double_door"].exterior and by["window"].exterior and not by["door"].exterior
    ids = {w.id for w in walls}
    assert all(o.wall_id in ids for o in ops)


def test_bridges_are_joined_to_neighbouring_walls():
    walls, ops = _detect(BOX_PLAN)
    w = {x.id: x for x in walls}
    window_bridge = w[next(o for o in ops if o.kind == "window").wall_id]
    assert window_bridge.wall_at_start and window_bridge.wall_at_end


def test_open_passage_gets_no_opening():
    plan = replace(BOX_PLAN, doors=[], windows=[], labels=[],
                   walls=BOX_PLAN.walls[:4] + [((3.5, 0), (3.5, 1.0)), ((3.5, 1.9), (3.5, 4))])
    _, ops = _detect(plan)
    assert ops == []


@pytest.mark.reference
def test_reference_openings():
    g = load_gray("tests/fixtures/edc_stueplan.png")
    mask, t = wall_mask(g)
    _, ops = detect_openings(g, mask, vectorize_walls(mask, t), t, 131.3)
    kinds = sorted(o.kind for o in ops)
    assert kinds.count("window") == 2 and kinds.count("double_door") == 1 and kinds.count("door") == 3, kinds
    assert sum(o.exterior for o in ops if o.kind == "door") == 1  # the front door


@pytest.mark.reference
def test_reference_bridges_only_span_their_opening():
    g = load_gray("tests/fixtures/edc_stueplan.png")
    mask, t = wall_mask(g)
    walls, ops = detect_openings(g, mask, vectorize_walls(mask, t), t, 131.3)
    by = {w.id: w for w in walls}
    for o in ops:
        b = by[o.wall_id]
        length = ((b.end[0] - b.start[0]) ** 2 + (b.end[1] - b.start[1]) ** 2) ** 0.5
        assert length <= o.width + 3 * t, (o, b)
