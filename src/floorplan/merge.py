"""Put several floors (metre plans) next to each other in one plan, each with a label under it."""
from __future__ import annotations

from dataclasses import replace

from floorplan.model import Label, Plan, Pt

LABEL_OFFSET_M = 0.8  # label distance below a floor


def _bbox(plan: Plan) -> tuple[float, float, float, float]:
    pts = [p for w in plan.walls for p in (w.start, w.end)] + [p for r in plan.rooms for p in r.polygon]
    if not pts:
        return 0.0, 0.0, 0.0, 0.0
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def merge_side_by_side(floors: list[tuple[Plan, str]], gap_m: float = 2.0) -> Plan:
    """Floors left to right in the given order, top edges aligned, gap_m between their bounding boxes."""
    walls, openings, rooms, labels = [], [], [], []
    x = 0.0
    for n, (plan, caption) in enumerate(floors, start=1):
        if plan.units != "m":
            raise ValueError("merge_side_by_side needs plans in metres")
        x0, y0, x1, y1 = _bbox(plan)
        dx, dy = x - x0, -y0

        def pt(p: Pt) -> Pt:
            return (p[0] + dx, p[1] + dy)

        def ref(i: str | None) -> str | None:
            return f"f{n}-{i}" if i else None

        walls += [replace(w, id=ref(w.id), start=pt(w.start), end=pt(w.end), wall_at_start=ref(w.wall_at_start),
                          wall_at_end=ref(w.wall_at_end), height=w.height or plan.wall_height) for w in plan.walls]
        openings += [replace(o, id=ref(o.id), wall_id=ref(o.wall_id), center=pt(o.center)) for o in plan.openings]
        rooms += [replace(r, polygon=[pt(p) for p in r.polygon]) for r in plan.rooms]
        labels += [replace(lb, position=pt(lb.position)) for lb in plan.labels]
        labels.append(Label(caption, ((x1 - x0) / 2 + x, y1 - y0 + LABEL_OFFSET_M)))
        x += x1 - x0 + gap_m
    first = floors[0][0]
    return Plan(walls, openings, rooms, wall_height=first.wall_height, scale_px_per_m=first.scale_px_per_m,
                units="m", source_image="; ".join(p.source_image for p, _ in floors if p.source_image), labels=labels)
