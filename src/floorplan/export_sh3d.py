"""Write a metre Plan as a Sweet Home 3D home (.sh3d = ZIP with Home.xml and model files).

Sweet Home 3D 7.x opens a .sh3d containing only Home.xml (plus the files it references)
when the user opens it in the app; model/icon attributes are ZIP entry names.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
import zipfile
from importlib import resources

from floorplan.model import Opening, Plan

COMMON = {"creator": "eTeks", "license": "GNU GPL / CC-BY", "movable": "false",
          "cutOutShape": "M0,0 v1 h1 v-1 z", "wallCutOutOnBothSides": "true"}


def _cm(v: float) -> str:
    return repr(round(float(v) * 100, 4))


def _num(v: float) -> str:
    return repr(round(float(v), 6))


def _catalog() -> dict:
    return json.loads(resources.files("floorplan.assets").joinpath("catalog.json").read_text(encoding="utf-8"))


def _entry(o: Opening) -> str:
    if o.kind == "door":
        return "front_door" if o.exterior else "door"
    return o.kind


def write_sh3d(plan: Plan, path: str) -> None:
    if plan.units != "m":
        raise ValueError("write_sh3d needs a plan in metres; call Plan.to_metres() first")
    catalog = _catalog()
    walls = {w.id: w for w in plan.walls}

    home = ET.Element("home", {"version": "7400", "camera": "topCamera", "wallHeight": _cm(plan.wall_height)})
    for w in plan.walls:
        attrs = {"id": w.id}
        if w.wall_at_start:
            attrs["wallAtStart"] = w.wall_at_start
        if w.wall_at_end:
            attrs["wallAtEnd"] = w.wall_at_end
        attrs.update(xStart=_cm(w.start[0]), yStart=_cm(w.start[1]), xEnd=_cm(w.end[0]), yEnd=_cm(w.end[1]),
                     height=_cm(w.height or plan.wall_height), thickness=_cm(w.thickness))
        ET.SubElement(home, "wall", attrs)

    used: set[str] = set()
    for o in plan.openings:
        c = catalog[_entry(o)]
        used.add(c["file"])
        wall_cm = walls[o.wall_id].thickness * 100 if o.wall_id in walls else c["depth"] * c["wallThickness"]
        depth = wall_cm / c["wallThickness"]  # so the model's wall part is exactly as thick as the wall
        # Local y of the centre of the model's wall part; shift the piece so that it sits on the wall centre line.
        local = -depth / 2 + c["wallDistance"] * depth + c["wallThickness"] * depth / 2
        x = o.center[0] * 100 + math.sin(o.angle) * local
        y = o.center[1] * 100 - math.cos(o.angle) * local
        el = ET.SubElement(home, "doorOrWindow", {
            "id": o.id, "catalogId": c["catalogId"], "name": c["name"], "creator": COMMON["creator"],
            "model": f"models/{c['file']}.obj", "icon": f"icons/{c['file']}.png",
            "x": _num(x), "y": _num(y), "elevation": _num(c["elevation"]), "angle": _num(o.angle % (2 * math.pi)),
            "width": _cm(o.width), "depth": _num(depth), "height": _num(c["height"]),
            "license": COMMON["license"], "movable": COMMON["movable"],
            "wallThickness": _num(c["wallThickness"]), "wallDistance": _num(c["wallDistance"]),
            "cutOutShape": COMMON["cutOutShape"], "wallCutOutOnBothSides": COMMON["wallCutOutOnBothSides"],
        })
        for sash in c["sashes"]:
            ET.SubElement(el, "sash", sash)

    for i, r in enumerate(plan.rooms):
        el = ET.SubElement(home, "room", {"id": f"room{i}", "name": r.name, "areaVisible": "true", "ceilingFlat": "true"})
        for px, py in r.polygon:
            ET.SubElement(el, "point", {"x": _cm(px), "y": _cm(py)})

    for i, lb in enumerate(plan.labels):
        el = ET.SubElement(home, "label", {"id": f"label{i}", "x": _cm(lb.position[0]), "y": _cm(lb.position[1])})
        ET.SubElement(el, "text").text = lb.text  # Sweet Home 3D reads label text from a child element

    ET.indent(home)
    xml = ET.tostring(home, encoding="unicode", xml_declaration=False)
    assets = resources.files("floorplan.assets")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("Home.xml", ("<?xml version='1.0'?>\n" + xml + "\n").encode("utf-8"))
        for name in sorted(used):
            z.writestr(f"models/{name}.obj", assets.joinpath(f"{name}.obj").read_bytes())
            z.writestr(f"icons/{name}.png", assets.joinpath(f"{name}.png").read_bytes())
