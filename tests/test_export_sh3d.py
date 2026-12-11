import math
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from floorplan.export_sh3d import write_sh3d
from floorplan.model import Label, Opening, Plan, Room, Wall


def _sh3d_lib() -> str | None:
    try:
        loc = subprocess.run(["flatpak", "info", "--user", "--show-location", "com.sweethome3d.Sweethome3d"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    lib = Path(loc) / "files/lib/sweethome3d/lib"
    return str(lib) if loc and lib.is_dir() else None


SH3D_LIB = _sh3d_lib()


def _plan():
    return Plan(walls=[Wall("w0", (0, 0), (4, 0), 0.15, "w3", "w1"), Wall("w1", (4, 0), (4, 3), 0.15, "w0", "w2"),
                       Wall("w2", (4, 3), (0, 3), 0.15, "w1", "w3"), Wall("w3", (0, 3), (0, 0), 0.15, "w2", "w0")],
                openings=[Opening("o0", "door", "w0", (2, 0), 0.9, 0.0, True),
                          Opening("o1", "window", "w1", (4, 1.5), 1.2, math.pi / 2, True),
                          Opening("o2", "double_door", "w2", (2, 3), 1.6, math.pi, True)],
                rooms=[Room("Entré & Køkken", [(0, 0), (4, 0), (4, 3), (0, 3)])],
                wall_height=2.3, scale_px_per_m=100, units="m")


def test_xml_contents(tmp_path):
    p = tmp_path / "a.sh3d"
    write_sh3d(_plan(), str(p))
    z = zipfile.ZipFile(p)
    root = ET.fromstring(z.read("Home.xml").decode("utf-8"))
    assert root.get("wallHeight") == "230.0"
    w = root.findall("wall")
    assert len(w) == 4 and w[1].get("xStart") == "400.0" and w[0].get("thickness") == "15.0"
    assert w[0].get("wallAtEnd") == "w1"
    assert root.find("room").get("name") == "Entré & Køkken"
    dw = root.findall("doorOrWindow")
    assert {d.get("catalogId") for d in dw} == {"eTeks#frontDoor", "eTeks#window85x123", "eTeks#doubleFrenchWindow126x200"}
    for d in dw:
        assert d.get("model") in z.namelist() and d.get("icon") in z.namelist()


def test_interior_door_uses_plain_door_model(tmp_path):
    plan = _plan()
    plan.openings[0] = replace(plan.openings[0], exterior=False)
    p = tmp_path / "a.sh3d"
    write_sh3d(plan, str(p))
    root = ET.fromstring(zipfile.ZipFile(p).read("Home.xml"))
    assert "eTeks#door" in {d.get("catalogId") for d in root.findall("doorOrWindow")}


def test_wrong_units_rejected(tmp_path):
    with pytest.raises(ValueError):
        write_sh3d(replace(_plan(), units="px"), str(tmp_path / "x.sh3d"))


@pytest.mark.skipif(not SH3D_LIB, reason="Sweet Home 3D not installed")
def test_sweet_home_3d_loads_it(tmp_path):
    p = tmp_path / "a.sh3d"
    plan = _plan()
    plan.labels = [Label("Stueplan", (2, 5))]
    write_sh3d(plan, str(p))
    out = subprocess.run(["java", "-Djava.awt.headless=true", "-Dstdout.encoding=UTF-8", "-cp", f"{SH3D_LIB}/*",
                          "tools/Sh3dCheck.java", str(p)], capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert out.returncode == 0, out.stderr
    assert "walls=4 rooms=1 doors=3 joined=4 height=230.0" in out.stdout
    assert "room Entré & Køkken 12.0" in out.stdout
    assert "labels=1" in out.stdout and "label Stueplan" in out.stdout


def test_wall_height_and_labels_in_xml(tmp_path):
    plan = _plan()
    plan.walls[1] = replace(plan.walls[1], height=2.6)
    plan.labels = [Label("Stueplan", (2, 5))]
    p = tmp_path / "a.sh3d"
    write_sh3d(plan, str(p))
    root = ET.fromstring(zipfile.ZipFile(p).read("Home.xml"))
    assert [w.get("height") for w in root.findall("wall")] == ["230.0", "260.0", "230.0", "230.0"]
    (label,) = root.findall("label")
    assert (label.findtext("text"), label.get("x"), label.get("y")) == ("Stueplan", "200.0", "500.0")
