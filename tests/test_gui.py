import os
import time
from pathlib import Path

import pytest
from PIL import Image

tkinter = pytest.importorskip("tkinter")
pytestmark = pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="needs a display")

from floorplan.gui import App  # noqa: E402
from floorplan.listing import ListingError  # noqa: E402
from floorplan.listing.convert import FloorResult, ListingResult  # noqa: E402
from floorplan.model import Plan  # noqa: E402


def _wait(app: App, until, timeout: float = 5.0) -> None:
    end = time.monotonic() + timeout
    while not until() and time.monotonic() < end:
        app.update()
        time.sleep(0.02)


def _result(tmp_path: Path) -> ListingResult:
    imgs = []
    for i in (1, 2):
        p = tmp_path / f"plan-{i}.png"
        Image.new("RGB", (400, 300), "white").save(p)
        imgs.append(p)
    plan = Plan([], [], [], 2.5, 100, units="m")
    return ListingResult("Skæring Have 10, 8250 Egå", tmp_path, tmp_path / "x.sh3d",
                         [FloorResult("Stueplan", imgs[0], True), FloorResult("1. sal", imgs[1], False, "no scale")], plan)


def test_window_shows_result(tmp_path):
    def convert(url, out_root, progress):
        progress("Fetching estate.dk…")
        return _result(tmp_path)

    app = App(convert=convert, out_root=tmp_path)
    try:
        app.start("https://www.estate.dk/villa/1")
        _wait(app, lambda: str(app.open_button["state"]) == "normal")
        assert app.name_label["text"] == "Skæring Have 10, 8250 Egå"
        assert "Wrote" in app.status_text()
        assert str(app.folder_button["state"]) == "normal" and str(app.convert_button["state"]) == "normal"
        assert [c["text"] for c in app.floor_captions] == ["✓ Stueplan", "✗ 1. sal: no scale"]
    finally:
        app.destroy()


def test_window_shows_error(tmp_path):
    def convert(url, out_root, progress):
        raise ListingError("No floor plans found on this page.")

    app = App(convert=convert, out_root=tmp_path)
    try:
        app.start("https://www.estate.dk/villa/1")
        _wait(app, lambda: "No floor plans" in app.status_text())
        assert "No floor plans found on this page." in app.status_text()
        assert str(app.open_button["state"]) == "disabled"
        assert str(app.convert_button["state"]) == "normal"
    finally:
        app.destroy()


def test_unexpected_error_is_shown_plainly(tmp_path):
    def convert(url, out_root, progress):
        raise RuntimeError("boom")

    app = App(convert=convert, out_root=tmp_path)
    try:
        app.start("https://www.estate.dk/villa/1")
        _wait(app, lambda: "boom" in app.status_text())
        assert "Something went wrong: boom" in app.status_text()
    finally:
        app.destroy()
