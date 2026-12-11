import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from floorplan.listing import ListingError
from floorplan.listing.convert import ListingResult, convert_listing, describe
from floorplan.listing.fetch import Response
from synth import BOX_PLAN, render

ESTATE = "https://www.estate.dk/villa/8250/skaeringhave/n270109/n2701090001082"
GOOD = cv2.imencode(".png", render(BOX_PLAN))[1].tobytes()
NO_LABELS = cv2.imencode(".png", render(replace(BOX_PLAN, labels=[])))[1].tobytes()
NOISE = cv2.imencode(".png", np.random.default_rng(0).integers(0, 255, (800, 1200, 3), np.uint8))[1].tobytes()


def estate_page(n_floors: int) -> str:
    slides = "".join(f'<li><img class="floorplan__drawing" src="https://estate.mindworking.eu/p{i}?w=2100" /></li>'
                     for i in range(1, n_floors + 1))
    return (f"<html><head><title>Til salg - Skæring Have 10, 8250 Egå - Estate Ejendomsmægler</title></head><body>"
            f'<script type="application/ld+json">{{"address": {{"@type": "PostalAddress", "streetAddress": "Skæring Have 10",'
            f'"addressLocality": "Egå", "postalCode": "8250"}}}}</script>'
            f'<div id="hero-slider-floorplan"><ul class="slides">{slides}</ul></div></body></html>')


class FakeWeb:
    """Serves pages and images by URL (query string ignored); records what was asked for."""

    def __init__(self, pages: dict[str, Response | bytes | str]):
        self.pages, self.asked = pages, []

    def __call__(self, url: str) -> Response:
        self.asked.append(url)
        v = self.pages.get(url.split("?")[0])
        if v is None:
            return Response(url, 404, "text/html", b"not found")
        if isinstance(v, Response):
            return v
        if isinstance(v, str):
            return Response(url, 200, "text/html; charset=utf-8", v.encode())
        return Response(url, 200, "image/png", v)


def test_two_floors_one_file(tmp_path):
    web = FakeWeb({ESTATE: estate_page(2), "https://estate.mindworking.eu/p1": GOOD, "https://estate.mindworking.eu/p2": GOOD})
    r = convert_listing(ESTATE, tmp_path, get=web)
    assert r.folder == tmp_path / "Skæring Have 10, 8250 Egå"
    assert r.sh3d == r.folder / "Skæring Have 10, 8250 Egå.sh3d" and r.sh3d.exists()
    data = json.loads(r.sh3d.with_suffix(".json").read_text(encoding="utf-8"))
    assert {w["id"][:3] for w in data["walls"]} == {"f1-", "f2-"}
    assert [lb["text"] for lb in data["labels"]] == ["Plan 1", "Plan 2"]
    for f in ("plan-1.png", "plan-1-debug.png", "plan-2.png", "plan-2-debug.png"):
        assert (r.folder / f).exists()
    assert [f.ok for f in r.floors] == [True, True]


def test_failed_floor_is_reported(tmp_path):
    web = FakeWeb({ESTATE: estate_page(2), "https://estate.mindworking.eu/p1": GOOD,
                   "https://estate.mindworking.eu/p2": NO_LABELS})
    r = convert_listing(ESTATE, tmp_path, get=web)
    assert r.sh3d is not None and r.sh3d.exists()
    assert [f.ok for f in r.floors] == [True, False]
    assert "scale" in r.floors[1].reason
    assert any("✗ Plan 2" in line for line in describe(r))


def test_download_failure_is_reported(tmp_path):
    web = FakeWeb({ESTATE: estate_page(2), "https://estate.mindworking.eu/p1": GOOD})
    r = convert_listing(ESTATE, tmp_path, get=web)
    assert [f.ok for f in r.floors] == [True, False] and "404" in r.floors[1].reason


def test_rerun_replaces_folder(tmp_path):
    imgs = {"https://estate.mindworking.eu/p1": GOOD, "https://estate.mindworking.eu/p2": GOOD}
    convert_listing(ESTATE, tmp_path, get=FakeWeb({ESTATE: estate_page(2), **imgs}))
    (tmp_path / "keep-me.txt").write_text("other homes' files stay")
    r = convert_listing(ESTATE, tmp_path, get=FakeWeb({ESTATE: estate_page(1), **imgs}))
    assert not (r.folder / "plan-2.png").exists()
    assert (tmp_path / "keep-me.txt").exists()


def test_bot_check_message(tmp_path):
    url = "https://www.boligsiden.dk/adresse/x"
    web = FakeWeb({url: Response(url, 403, "text/html", b"<title>Just a moment...</title>")})
    with pytest.raises(ListingError, match="Boligsiden") as e:
        convert_listing(url, tmp_path, get=web)
    assert "agent" in str(e.value)


def test_aggregator_page_without_redirect_gets_same_message(tmp_path):
    url = "https://www.boliga.dk/bolig/1"
    with pytest.raises(ListingError, match="Boliga"):
        convert_listing(url, tmp_path, get=FakeWeb({url: "<html>a listing</html>"}))


def test_aggregator_redirect_note(tmp_path):
    url = "https://www.boligsiden.dk/viderestilling/1"
    web = FakeWeb({url: Response(ESTATE, 200, "text/html", estate_page(1).encode()),
                   "https://estate.mindworking.eu/p1": GOOD})
    r = convert_listing(url, tmp_path, get=web)
    assert r.note == f"Boligsiden link: using the agent's page {ESTATE}"
    assert describe(r)[0] == r.note


def test_link_cleanup(tmp_path):
    web = FakeWeb({"https://www.estate.dk/villa/1": estate_page(1), "https://estate.mindworking.eu/p1": GOOD})
    convert_listing("  www.estate.dk/villa/1 \n", tmp_path, get=web)
    assert web.asked[0] == "https://www.estate.dk/villa/1"


def test_network_error(tmp_path):
    def down(url):
        raise ListingError("Could not reach estate.dk: timed out")
    with pytest.raises(ListingError, match="Could not reach estate.dk"):
        convert_listing(ESTATE, tmp_path, get=down)


def test_no_plans(tmp_path):
    with pytest.raises(ListingError, match="No floor plans found on this page."):
        convert_listing(ESTATE, tmp_path, get=FakeWeb({ESTATE: "<html><title>Hus</title></html>"}))


def test_fallback_used_for_unknown_site(tmp_path):
    url = "https://www.lille-maegler.dk/sag/42"
    page = '<img src="https://cdn.lille.dk/photo.png"><img src="https://cdn.lille.dk/plan.png">'
    r = convert_listing(url, tmp_path, get=FakeWeb({url: page, "https://cdn.lille.dk/photo.png": NOISE,
                                                    "https://cdn.lille.dk/plan.png": GOOD}))
    assert [f.ok for f in r.floors] == [True]
    assert r.folder.name == "sag 42"


def test_describe_lines(tmp_path):
    web = FakeWeb({ESTATE: estate_page(1), "https://estate.mindworking.eu/p1": GOOD})
    r = convert_listing(ESTATE, tmp_path, get=web)
    lines = describe(r)
    assert lines[0] == "Skæring Have 10, 8250 Egå"
    assert lines[1] == "✓ Plan 1"
    assert lines[-1].startswith(f"Wrote {r.sh3d}: 1 floor, ")


def test_describe_when_nothing_converted():
    r = ListingResult("X", Path("/x"), None, [])
    assert describe(r)[-1] == "No floor plan could be converted."


def test_dotdot_name_never_deletes_outside_its_folder(tmp_path):
    out_root = tmp_path / "out"
    out_root.mkdir()
    (tmp_path / "precious.txt").write_text("keep")
    url = "https://www.lille-maegler.dk/.."
    page = '<img src="https://cdn.lille.dk/plan.png">'
    r = convert_listing(url, out_root, get=FakeWeb({"https://www.lille-maegler.dk/": page, url: page,
                                                    "https://cdn.lille.dk/plan.png": GOOD}))
    assert (tmp_path / "precious.txt").exists()
    assert r.folder.parent == out_root


def test_network_error_on_one_image_is_a_failed_floor(tmp_path):
    web = FakeWeb({ESTATE: estate_page(2), "https://estate.mindworking.eu/p1": GOOD})

    def flaky(url):
        if "p2" in url:
            raise ListingError("Could not reach estate.mindworking.eu: timed out")
        return web(url)
    r = convert_listing(ESTATE, tmp_path, get=flaky)
    assert [f.ok for f in r.floors] == [True, False] and "timed out" in r.floors[1].reason
    assert r.sh3d is not None


def test_network_error_on_a_fallback_picture_is_skipped(tmp_path):
    url = "https://www.lille-maegler.dk/sag/42"
    web = FakeWeb({url: '<img src="https://cdn.lille.dk/a.png"><img src="https://cdn.lille.dk/plan.png">',
                   "https://cdn.lille.dk/plan.png": GOOD})

    def flaky(u):
        if u.endswith("a.png"):
            raise ListingError("Could not reach cdn.lille.dk: timed out")
        return web(u)
    assert [f.ok for f in convert_listing(url, tmp_path, get=flaky).floors] == [True]
