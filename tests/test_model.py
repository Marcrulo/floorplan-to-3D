from floorplan.model import Opening, Plan, Room, Wall


def test_json_roundtrip_keeps_danish_names():
    p = Plan(walls=[Wall("w0", (0, 0), (100, 0), 20, None, "w1"), Wall("w1", (100, 0), (100, 50), 20, "w0")],
             openings=[Opening("o0", "door", "w0", (50, 0), 30, 0.0, True)],
             rooms=[Room("Køkken/Stue", [(0, 0), (100, 0), (100, 50)])],
             wall_height=2.3, scale_px_per_m=100.0)
    q = Plan.from_json(p.to_json())
    assert q == p
    assert "Køkken" in p.to_json()


def test_to_metres_scales_and_translates():
    p = Plan(walls=[Wall("w0", (200, 300), (400, 300), 20)], openings=[],
             rooms=[Room("A", [(200, 300), (400, 300), (400, 500)])],
             wall_height=2.5, scale_px_per_m=100.0)
    m = p.to_metres()
    assert m.units == "m"
    assert m.walls[0].start == (0.0, 0.0) and m.walls[0].end == (2.0, 0.0)
    assert m.walls[0].thickness == 0.2
    assert m.rooms[0].polygon[2] == (2.0, 2.0)
    assert m.wall_height == 2.5


def test_json_roundtrip_with_labels_and_wall_height():
    from floorplan.model import Label
    p = Plan(walls=[Wall("w0", (0, 0), (4, 0), 0.2, height=2.6)], openings=[], rooms=[],
             wall_height=2.3, scale_px_per_m=100.0, units="m", labels=[Label("Stueplan", (2.0, 5.0))])
    assert Plan.from_json(p.to_json()) == p


def test_from_json_without_labels():
    import json
    d = json.loads(Plan(walls=[], openings=[], rooms=[], wall_height=2.5, scale_px_per_m=1.0).to_json())
    d.pop("labels", None)
    assert Plan.from_json(json.dumps(d)).labels == []


def test_to_metres_scales_labels():
    from floorplan.model import Label
    p = Plan(walls=[Wall("w0", (100, 50), (300, 50), 20)], openings=[], rooms=[],
             wall_height=2.5, scale_px_per_m=100.0, labels=[Label("A", (200, 100))])
    assert p.to_metres().labels[0].position == (1.0, 0.5)
