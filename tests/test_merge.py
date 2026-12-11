import math

from floorplan.merge import merge_side_by_side
from floorplan.model import Opening, Plan, Room, Wall


def _box(w: float, h: float, height: float, with_room: bool = False) -> Plan:
    walls = [Wall("w0", (0, 0), (w, 0), 0.15, "w3", "w1"), Wall("w1", (w, 0), (w, h), 0.15, "w0", "w2"),
             Wall("w2", (w, h), (0, h), 0.15, "w1", "w3"), Wall("w3", (0, h), (0, 0), 0.15, "w2", "w0")]
    openings = [Opening("o0", "door", "w0", (w / 2, 0), 0.9, 0.0, True)] if with_room else []
    rooms = [Room("Stue", [(0, 0), (w, 0), (w, h), (0, h)])] if with_room else []
    return Plan(walls, openings, rooms, wall_height=height, scale_px_per_m=100, units="m")


A = _box(4, 3, 2.3)
B = _box(6, 5, 2.5, with_room=True)


def _xs(plan, prefix):
    return [p[0] for w in plan.walls if w.id.startswith(prefix) for p in (w.start, w.end)]


def _ys(plan, prefix):
    return [p[1] for w in plan.walls if w.id.startswith(prefix) for p in (w.start, w.end)]


def test_second_floor_starts_after_gap():
    m = merge_side_by_side([(A, "Stueplan"), (B, "1. sal")])
    assert min(_xs(m, "f2-")) == 4 + 2.0
    assert min(_ys(m, "f1-")) == 0 and min(_ys(m, "f2-")) == 0


def test_ids_unique_and_references_follow():
    m = merge_side_by_side([(A, "Stueplan"), (B, "1. sal")])
    ids = [w.id for w in m.walls]
    assert len(ids) == len(set(ids)) == 8
    for w in m.walls:
        assert w.wall_at_start in ids and w.wall_at_end in ids
        assert w.wall_at_start[:3] == w.id[:3]
    assert [o.wall_id for o in m.openings] == ["f2-w0"]
    assert m.openings[0].id == "f2-o0" and m.openings[0].center == (6 + 3, 0)
    assert m.rooms[0].polygon[0] == (6, 0)


def test_each_wall_keeps_its_floor_height():
    m = merge_side_by_side([(A, "Stueplan"), (B, "1. sal")])
    assert {w.height for w in m.walls if w.id.startswith("f1-")} == {2.3}
    assert {w.height for w in m.walls if w.id.startswith("f2-")} == {2.5}


def test_labels_under_each_floor():
    m = merge_side_by_side([(A, "Stueplan"), (B, "1. sal")])
    assert [lb.text for lb in m.labels] == ["Stueplan", "1. sal"]
    assert m.labels[0].position == (2.0, 3 + 0.8)
    assert m.labels[1].position == (6 + 3.0, 5 + 0.8)


def test_single_floor_is_unchanged_plus_label():
    shifted = _box(4, 3, 2.3)
    shifted.walls = [type(w)(w.id, (w.start[0] + 1, w.start[1] + 1), (w.end[0] + 1, w.end[1] + 1), w.thickness,
                             w.wall_at_start, w.wall_at_end) for w in shifted.walls]
    m = merge_side_by_side([(shifted, "Plan 1")])
    assert [(w.start, w.end) for w in m.walls] == [(w.start, w.end) for w in A.walls]
    assert len(m.labels) == 1 and m.wall_height == 2.3 and m.units == "m"
    assert all(math.isclose(w.thickness, 0.15) for w in m.walls)
