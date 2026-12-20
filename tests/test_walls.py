import math
from dataclasses import replace

import cv2

from floorplan.image import wall_mask
from floorplan.walls import vectorize_walls
from synth import BOX_PLAN, SynthPlan, render, to_px


def _near(a, b, tol):
    return math.dist(a, b) <= tol


def _vec(plan):
    mask, t = wall_mask(cv2.cvtColor(render(plan), cv2.COLOR_BGR2GRAY))
    return vectorize_walls(mask, t)


def test_box_walls_recovered():
    plan = replace(BOX_PLAN, doors=[], windows=[], labels=[])
    walls = _vec(plan)
    assert len(walls) == 7  # top and bottom split at the interior wall's T-junctions (4) + left + right + interior
    corners = [to_px(plan, c) for c in [(0, 0), (6, 0), (6, 4), (0, 4)]]
    ends = [w.start for w in walls] + [w.end for w in walls]
    for c in corners:
        assert any(_near(c, e, 3) for e in ends)
    for w in walls:  # axis-aligned exactly
        assert w.start[0] == w.end[0] or w.start[1] == w.end[1]
    corner_walls = [w for w in walls if any(_near(w.start, c, 3) or _near(w.end, c, 3) for c in corners)]
    assert all(w.wall_at_start or w.wall_at_end for w in corner_walls)


def test_diagonal_wall_kept():
    plan = SynthPlan(walls=[((0, 0), (4, 0)), ((4, 0), (4, 3)), ((4, 3), (0, 3)), ((0, 3), (0, 0)), ((0, 1.5), (2, 3))],
                     doors=[], windows=[], labels=[], px_per_m=100)
    diag = [w for w in _vec(plan) if w.start[0] != w.end[0] and w.start[1] != w.end[1]]
    assert len(diag) == 1
    a = math.degrees(math.atan2(diag[0].end[1] - diag[0].start[1], diag[0].end[0] - diag[0].start[0])) % 180
    assert abs(a - 36.87) < 3


def test_free_end_reaches_wall_face():
    plan = SynthPlan(walls=[((0, 0), (3, 0))], doors=[], windows=[], labels=[], px_per_m=100)
    (w,) = _vec(plan)
    xs = sorted([w.start[0], w.end[0]])
    assert abs(xs[0] - (to_px(plan, (0, 0))[0] - 7.5)) <= 3
    assert abs(xs[1] - (to_px(plan, (3, 0))[0] + 7.5)) <= 3


def test_each_wall_keeps_its_own_thickness():
    img = render(replace(BOX_PLAN, doors=[], windows=[], labels=[]))
    a = tuple(map(int, to_px(BOX_PLAN, (3.5, 2.0))))
    b = tuple(map(int, to_px(BOX_PLAN, (6.0, 2.0))))
    cv2.line(img, a, b, (0, 0, 0), 9)  # thinner interior wall
    mask, t = wall_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    walls = vectorize_walls(mask, t)
    thin = [w for w in walls if w.start[1] == w.end[1] and abs(w.start[1] - a[1]) < 3]
    assert thin and all(abs(w.thickness - 9) <= 2 for w in thin)
    outer = [w for w in walls if w.start[0] == w.end[0] and abs(w.start[0] - to_px(BOX_PLAN, (0, 0))[0]) < 3]
    assert outer and all(abs(w.thickness - 15) <= 2 for w in outer)


def test_wall_pieces_across_a_gap_share_their_line():
    img = render(replace(BOX_PLAN, doors=[], windows=[], labels=[], walls=BOX_PLAN.walls[:3] + [((0, 4), (0, 2.8)), ((0, 1.2), (0, 0))]))
    x0, _ = map(int, to_px(BOX_PLAN, (0, 0)))
    _, y1 = map(int, to_px(BOX_PLAN, (0, 1.2)))
    img[: y1 - 10, x0 - 20:x0 + 20] = 255  # redraw the upper left piece 4 px further right
    a = tuple(map(int, to_px(BOX_PLAN, (0, 0))))
    cv2.rectangle(img, (a[0] - 7 + 4, a[1] - 7), (a[0] + 7 + 4, y1), (0, 0, 0), -1)
    mask, t = wall_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    left = [w for w in vectorize_walls(mask, t) if w.start[0] == w.end[0] and w.start[0] < x0 + 20]
    assert len(left) == 2 and left[0].start[0] == left[1].start[0]


def test_corner_block_becomes_an_l():
    # home.dk: square blocks of wall at the corners beside a window skeletonise to fat diagonals; the window
    # between them then lines up with no wall.
    import numpy as np
    plan = SynthPlan(walls=[((0, 0), (6, 0)), ((6, 0), (6, 4)), ((6, 4), (0, 4)), ((0, 4), (0, 3.4)), ((0, 0.6), (0, 0))],
                     doors=[], windows=[], labels=[], px_per_m=100)
    img = render(plan)
    for a, b in (((0, 0), (0.6, 0.6)), ((0, 3.4), (0.6, 4))):
        pa, pb = to_px(plan, a), to_px(plan, b)
        cv2.rectangle(img, (round(pa[0]) - 7, round(pa[1]) - 7),
                      (round(pb[0]), round(pb[1]) + (7 if b[1] == 4 else 0)), (0, 0, 0), -1)
    mask, t = wall_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    walls = vectorize_walls(mask, t)
    assert all(w.start[0] == w.end[0] or w.start[1] == w.end[1] for w in walls)  # no diagonals
    ends = [p for w in walls for p in (w.start, w.end)
            if sum(math.dist(p, q) < 1 for v in walls for q in (v.start, v.end)) == 1]
    assert len(ends) == 2  # the two free ends face each other across the gap, near enough for a window
    (x0, y0), (x1, y1) = ends
    assert abs(x0 - x1) < abs(y0 - y1) * math.tan(math.radians(20))


def test_wall_a_few_degrees_off_is_square():  # Elmehusene: walls came out 3-10 degrees off, as drawn by the skeleton
    plan = SynthPlan(walls=[((0, 0), (4, 0)), ((4, 0), (4, 3)), ((4, 3), (0, 3)), ((0, 3), (0, 0)),
                            ((2.0, 0), (2.3, 3))], doors=[], windows=[], labels=[], px_per_m=100)
    walls = _vec(plan)
    assert all(w.start[0] == w.end[0] or w.start[1] == w.end[1] for w in walls)


def test_block_at_a_wall_end_does_not_pull_the_wall_aside():  # EDC: a pillar beside a door moved its wall 8 px
    plan = SynthPlan(walls=[((0, 0), (4, 0)), ((4, 0), (4, 3)), ((4, 3), (0, 3)), ((0, 3), (0, 0)),
                            ((2, 0), (2, 3))], doors=[], windows=[], labels=[], px_per_m=100)
    img = render(plan)
    x, y = to_px(plan, (2, 3))
    cv2.rectangle(img, (int(x), int(y - 45)), (int(x + 30), int(y)), (0, 0, 0), -1)
    mask, t = wall_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    inner = [w for w in vectorize_walls(mask, t) if w.start[0] == w.end[0] and abs(w.start[0] - x) < 20]
    assert inner and all(abs(w.start[0] - x) <= 2 for w in inner)


def _stem_to_crossbar(gap: float, t: float = 20.0):
    """A crossbar from (0, 0) to (200, 0) and a stem coming up from below that stops gap px short of it."""
    from floorplan.walls import _close_tjunctions
    nodes = {0: [0.0, 0.0], 1: [200.0, 0.0], 2: [100.0, gap], 3: [100.0, 150.0]}
    _close_tjunctions(nodes, [(0, 1), (2, 3)], t)
    return nodes


def test_stem_just_short_of_a_wall_is_pulled_onto_it():  # Marcus Bolig: rooms leaked through sub-door gaps
    nodes = _stem_to_crossbar(gap=10.0)  # 0.5 t short
    assert nodes[2] == [100.0, 0.0]
    assert nodes[0] == [0.0, 0.0] and nodes[1] == [200.0, 0.0]  # the crossbar stays put


def test_door_width_gap_is_not_closed():
    nodes = _stem_to_crossbar(gap=90.0)  # 0.9 m at 100 px/m, a door: 4.5 t
    assert nodes[2] == [100.0, 90.0]


def test_stem_already_touching_is_left_alone():
    nodes = _stem_to_crossbar(gap=3.0)  # under 0.3 t: already joined, no need to move it
    assert nodes[2] == [100.0, 3.0]
