import pytest
from dataclasses import replace

import cv2

from floorplan.image import load_gray, normalize_resolution, wall_mask
from floorplan.openings import detect_openings
from floorplan.walls import vectorize_walls
from synth import BOX_PLAN, render


def _detect(plan):
    g = cv2.cvtColor(render(plan), cv2.COLOR_BGR2GRAY)
    mask, t = wall_mask(g)
    return detect_openings(g, mask, vectorize_walls(mask, t), t, plan.px_per_m)


def _detect_image(plan, tmp_path):
    """Through the image path the pipeline uses: file, colour handling, resolution normalisation."""
    p = tmp_path / "plan.png"
    cv2.imwrite(str(p), render(plan))
    g, factor = normalize_resolution(load_gray(str(p)))
    mask, t = wall_mask(g)
    ppm = plan.px_per_m * factor
    return (*detect_openings(g, mask, vectorize_walls(mask, t), t, ppm), ppm)


LEAF_PLAN = replace(BOX_PLAN, style="leaf", px_per_m=170,
                    doors=[((3.5, 1.0), (3.5, 1.9), "single"), ((0, 1.2), (0, 2.1), "single")])


def test_leaf_style_doors_and_band_windows(tmp_path):
    _, ops, _ = _detect_image(LEAF_PLAN, tmp_path)
    assert sorted(o.kind for o in ops) == ["door", "door", "window"]
    assert sorted(o.exterior for o in ops if o.kind == "door") == [False, True]


def test_wide_window(tmp_path):
    plan = replace(BOX_PLAN, doors=[], labels=[], windows=[((1.0, 4.0), (4.2, 4.0))],
                   walls=BOX_PLAN.walls[:3] + [((0, 4), (0, 0)), ((5.0, 0), (5.0, 4))])
    _, ops = _detect(plan)
    assert [o.kind for o in ops] == ["window"]
    assert abs(ops[0].width / 100 - 3.2) < 0.1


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
    from floorplan.ocr import read_words
    # with the plan's words, as the pipeline does: a room label sits inside one door's swing
    _, ops = detect_openings(g, mask, vectorize_walls(mask, t), t, 131.3, read_words(g, mask))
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


@pytest.mark.parametrize("style", ["classic", "leaf"])
def test_door_right_beside_window_in_one_gap(tmp_path, style):
    # No wall between the window (1.0-2.2 m) and the door (2.2-3.1 m) in the bottom wall.
    plan = replace(BOX_PLAN, style=style, labels=[], windows=[((1.0, 4.0), (2.2, 4.0))],
                   doors=[((3.1, 4.0), (2.2, 4.0), "single")])
    _, ops, ppm = _detect_image(plan, tmp_path)
    by = sorted((o.kind, round(o.width / ppm, 1)) for o in ops)
    assert by == [("door", 0.9), ("window", 1.2)]


@pytest.mark.parametrize("style", ["classic", "leaf"])
def test_door_ending_at_the_side_of_another_wall(tmp_path, style):
    # The inner wall stops 1 m short of the bottom wall; the door fills that gap, so its far jamb is the
    # bottom wall's side, where no wall ends.
    plan = replace(BOX_PLAN, style=style, labels=[], windows=[],
                   walls=BOX_PLAN.walls[:4] + [((3.5, 0), (3.5, 3.0))],
                   doors=[((3.5, 3.0), (3.5, 3.925), "single")])
    _, ops, ppm = _detect_image(plan, tmp_path)
    assert [(o.kind, round(o.width / ppm, 1)) for o in ops] == [("door", 0.9)]


def test_glazing_lines_in_an_inner_wall_make_a_door():
    # Threshold lines drawn across an inner doorway look like a window's lines; inside the home it is a door.
    plan = replace(BOX_PLAN, doors=[], labels=[], windows=[((3.5, 1.0), (3.5, 1.9)), ((1.0, 4.0), (2.2, 4.0))])
    _, ops = _detect(plan)
    assert sorted((o.kind, o.exterior) for o in ops) == [("door", False), ("window", True)]


def _inner_gap_image(symbol):
    """BOX_PLAN without its inner door's arc: the inner wall gap (3.5, 1.0)-(3.5, 1.9) holds only `symbol`."""
    import numpy as np
    from synth import to_px
    plan = replace(BOX_PLAN, doors=[d for d in BOX_PLAN.doors if d[2] == "double"], labels=[],
                   walls=BOX_PLAN.walls[:4] + [((3.5, 0), (3.5, 1.0)), ((3.5, 1.9), (3.5, 4))])
    img = render(plan)
    (x, y0), (_, y1) = to_px(plan, (3.5, 1.0)), to_px(plan, (3.5, 1.9))
    symbol(img, int(x), int(y0), int(y1))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask, t = wall_mask(g)
    return g, mask, t, plan.px_per_m


def _double_arrow(img, x, y0, y1):
    cv2.line(img, (x, y0 + 4), (x, y1 - 4), (0, 0, 0), 1)
    for y, s in ((y0 + 4, 1), (y1 - 4, -1)):
        cv2.line(img, (x, y), (x - 6, y + 10 * s), (0, 0, 0), 1)
        cv2.line(img, (x, y), (x + 6, y + 10 * s), (0, 0, 0), 1)


def test_sliding_door_drawn_as_a_double_arrow():  # Fortvej's wardrobe: one line along an inner gap
    g, mask, t, ppm = _inner_gap_image(_double_arrow)
    _, ops = detect_openings(g, mask, vectorize_walls(mask, t), t, ppm)
    inner = [o for o in ops if not o.exterior]
    assert [o.kind for o in inner] == ["door"]
    assert inner[0].width / ppm == pytest.approx(0.75, abs=0.05)  # 0.9 m between wall ends, less half a wall each
    assert abs(inner[0].angle) == pytest.approx(1.5708, abs=0.05)  # along the wall, not slanted


def test_text_is_not_door_evidence():  # Fortvej: a "2,50m" label beside a gap was read as a door leaf
    from floorplan.ocr import Word
    walls, ops = _detect(BOX_PLAN)
    door = next(o for o in ops if o.kind == "door")
    g = cv2.cvtColor(render(BOX_PLAN), cv2.COLOR_BGR2GRAY)
    mask, t = wall_mask(g)
    x, y = door.center
    over_arc = (int(x - 110), int(y - 60), 120, 120)  # the inner door's arc swings left of its wall
    _, ops = detect_openings(g, mask, vectorize_walls(mask, t), t, 100, [Word("Bad", over_arc, 95)])
    assert "door" not in [o.kind for o in ops if not o.exterior]
    _, ops = detect_openings(g, mask, vectorize_walls(mask, t), t, 100, [Word("/", over_arc, 95)])
    assert "door" in [o.kind for o in ops if not o.exterior]


def test_door_drawn_in_light_grey():  # EDC draws arcs and leaves at grey ~165
    img = render(BOX_PLAN)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask, t = wall_mask(g)
    g[(g < 128) & ~mask] = 170
    _, ops = detect_openings(g, mask, vectorize_walls(mask, t), t, BOX_PLAN.px_per_m)
    assert "door" in [o.kind for o in ops if not o.exterior]


def _stair_treads(img, x, y0, y1):
    """Treads of a stair beside the gap, as far out as a door's swing would reach: lines across its circle."""
    w = y1 - y0
    for y in range(y0 - w, y1 + w, 5):
        cv2.line(img, (x - w - 10, y), (x - 12, y), (0, 0, 0), 1)
    cv2.line(img, (x - 12, y0 - w), (x - 12, y1 + w), (0, 0, 0), 1)


def test_stair_treads_are_not_a_door_swing(monkeypatch):
    import floorplan.openings as O
    g, mask, t, ppm = _inner_gap_image(_stair_treads)
    _, ops = detect_openings(g, mask, vectorize_walls(mask, t), t, ppm)
    assert [o.kind for o in ops if not o.exterior] == []
    monkeypatch.setattr(O, "SWING_MAX_INK", 1.0)  # without the check the treads pass for a door
    _, ops = detect_openings(g, mask, vectorize_walls(mask, t), t, ppm)
    assert [o.kind for o in ops if not o.exterior] != []


def test_no_gap_back_along_a_wall(monkeypatch):
    # Thomas Nielsen: a door's jamb is the free end of a short wall whose other end meets a wall running down
    # beside the door's swing. The jamb and that wall's far end looked like a slanted gap holding the same arc.
    import math
    import floorplan.openings as O
    plan = replace(BOX_PLAN, labels=[], windows=[], doors=[((2.4, 2.0), (3.2, 2.0), "single")],
                   walls=BOX_PLAN.walls[:4] + [((0, 2), (2.4, 2)), ((3.2, 2), (6, 2)), ((2.05, 2), (2.05, 2.85))])
    g = cv2.cvtColor(render(plan), cv2.COLOR_BGR2GRAY)
    mask, t = wall_mask(g)
    _, ops = detect_openings(g, mask, vectorize_walls(mask, t), t, plan.px_per_m)
    assert len(ops) == 1 and abs(math.sin(ops[0].angle)) < 0.1  # the real door only, along its wall
    monkeypatch.setattr(O, "BEHIND_COS", 2.0)  # without the rule the slanted gap is a door too
    _, ops = detect_openings(g, mask, vectorize_walls(mask, t), t, plan.px_per_m)
    assert len(ops) == 2


def test_windows_either_side_of_a_thin_pier():
    # Thomas Nielsen: two windows in one wall, between them a pier too thin to be in the wall mask.
    from synth import to_px
    plan = replace(BOX_PLAN, doors=[], labels=[], windows=[((0.8, 4.0), (2.4, 4.0))])
    img = render(plan)
    x, y = map(round, to_px(plan, (1.6, 4.0)))
    cv2.rectangle(img, (x - 3, y - 7), (x + 3, y + 7), (0, 0, 0), -1)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask, t = wall_mask(g)
    _, ops = detect_openings(g, mask, vectorize_walls(mask, t), t, plan.px_per_m)
    wins = sorted((round(o.center[0]), round(o.width)) for o in ops if o.kind == "window")
    assert len(wins) == 2 and all(abs(w - 77) <= 6 for _, w in wins)  # 0.8 m each, less half a wall and the pier


def test_door_beside_a_window_past_a_thin_pier():  # home.dk: a balcony door, a pier, then a window
    from synth import to_px
    plan = replace(BOX_PLAN, doors=[((3.1, 4.0), (2.2, 4.0), "single")], labels=[], windows=[((1.0, 4.0), (2.2, 4.0))])
    img = render(plan)
    x, y = map(round, to_px(plan, (2.2, 4.0)))
    cv2.rectangle(img, (x - 3, y - 7), (x + 3, y + 7), (0, 0, 0), -1)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask, t = wall_mask(g)
    _, ops = detect_openings(g, mask, vectorize_walls(mask, t), t, plan.px_per_m)
    assert sorted(o.kind for o in ops if o.center[1] > y - 20) == ["door", "window"]


def test_glazing_sees_a_one_pixel_line_in_the_middle():
    # Mæglerhuset: window lines 1 px wide, one on the wall's centre line. Whole-pixel steps from -t/2 sat on
    # half pixels, and rounding half to even stepped over the line on both sides.
    import numpy as np
    from floorplan.openings import _glazing
    ink = np.zeros((30, 120), bool)
    ink[13, 10:100] = True
    solid = np.zeros_like(ink)
    assert _glazing(ink, solid, (10.0, 13.0), (100.0, 13.0), 11.0)[0] == 1


def test_gap_a_few_degrees_off_is_squared():  # Elmehusene: a door beside the end of a stair wall slanted 4 degrees
    from floorplan.openings import _Node, _squared
    free_horizontal = _Node((100.0, 223.0), [("w13", "end")], (1.0, 0.0), [(1.0, 0.0)])
    free_vertical = _Node((200.0, 217.0), [("w14", "start")], (0.0, -1.0), [(0.0, -1.0)])
    a, b, moved = _squared(free_horizontal, free_vertical)
    assert moved is free_vertical and a == (100.0, 223.0) and b == (200.0, 223.0)
    corner = _Node((300.0, 230.0), [("w1", "end"), ("w2", "start")])
    assert _squared(free_horizontal, corner)[2] is None  # nothing to slide: the gap stays as it is
