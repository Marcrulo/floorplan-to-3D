from floorplan.cli import convert


def test_reference_plan(tmp_path):
    plan = convert("tests/fixtures/edc_stueplan.png", str(tmp_path / "ref.sh3d"))
    xs = [c for w in plan.walls for c in (w.start[0], w.end[0])]
    ys = [c for w in plan.walls for c in (w.start[1], w.end[1])]
    t = max(w.thickness for w in plan.walls)
    assert abs((max(xs) - min(xs) - t) - 7.79) / 7.79 < 0.03  # outer centre-line extent minus one thickness = interior
    assert abs((max(ys) - min(ys) - t) - 5.71) / 5.71 < 0.03
    assert plan.wall_height == 2.30
    names = sorted(r.name for r in plan.rooms)
    assert names in (sorted(["Køkken/Stue", "Bad", "Entre"]), sorted(["Køkken/Stue", "Bad", "Entré"]))
    kinds = sorted(o.kind for o in plan.openings)
    assert kinds.count("window") == 2 and kinds.count("double_door") == 1 and kinds.count("door") == 3
    assert len([o for o in plan.openings if o.kind == "door" and o.exterior]) == 1
    assert (tmp_path / "ref.json").exists()
