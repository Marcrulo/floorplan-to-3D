"""Plain data model shared by all pipeline stages and exporters.

Detection stages work in image pixels (``units="px"``); ``Plan.to_metres`` converts
to the metre plan that is written to ``plan.json`` and handed to exporters.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from typing import Literal

Pt = tuple[float, float]


@dataclass
class Wall:
    id: str
    start: Pt
    end: Pt
    thickness: float
    wall_at_start: str | None = None
    wall_at_end: str | None = None
    height: float | None = None  # metres; None means the plan's wall_height


@dataclass
class Opening:
    id: str
    kind: Literal["door", "double_door", "window"]
    wall_id: str
    center: Pt
    width: float
    angle: float  # radians, direction of the host wall: atan2(dy, dx) in image coordinates
    exterior: bool = False


@dataclass
class Room:
    name: str
    polygon: list[Pt]


@dataclass
class Label:
    """Free text on the plan, e.g. the name of a floor."""
    text: str
    position: Pt


@dataclass
class Plan:
    walls: list[Wall]
    openings: list[Opening]
    rooms: list[Room]
    wall_height: float  # metres
    scale_px_per_m: float
    units: Literal["px", "m"] = "px"
    source_image: str = ""
    labels: list[Label] = field(default_factory=list)

    def to_metres(self) -> Plan:
        if self.units == "m":
            return self
        s = self.scale_px_per_m
        xs = [p[0] for w in self.walls for p in (w.start, w.end)]
        ys = [p[1] for w in self.walls for p in (w.start, w.end)]
        ox, oy = (min(xs), min(ys)) if xs else (0.0, 0.0)

        def pt(p: Pt) -> Pt:
            return ((p[0] - ox) / s, (p[1] - oy) / s)

        return replace(
            self,
            walls=[replace(w, start=pt(w.start), end=pt(w.end), thickness=w.thickness / s) for w in self.walls],
            openings=[replace(o, center=pt(o.center), width=o.width / s) for o in self.openings],
            rooms=[replace(r, polygon=[pt(p) for p in r.polygon]) for r in self.rooms],
            labels=[replace(lb, position=pt(lb.position)) for lb in self.labels],
            units="m",
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @staticmethod
    def from_json(s: str) -> Plan:
        d = json.loads(s)
        tup = lambda p: (float(p[0]), float(p[1]))  # noqa: E731
        walls = [Wall(**{**w, "start": tup(w["start"]), "end": tup(w["end"])}) for w in d.pop("walls")]
        openings = [Opening(**{**o, "center": tup(o["center"])}) for o in d.pop("openings")]
        rooms = [Room(r["name"], [tup(p) for p in r["polygon"]]) for r in d.pop("rooms")]
        labels = [Label(lb["text"], tup(lb["position"])) for lb in d.pop("labels", [])]
        return Plan(walls=walls, openings=openings, rooms=rooms, labels=labels, **d)
