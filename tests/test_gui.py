import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

from floorplan.gui import Server
from floorplan.listing import ListingError
from floorplan.listing.convert import FloorResult, ListingResult
from floorplan.model import Plan


def _result(tmp_path: Path) -> ListingResult:
    imgs = []
    for i in (1, 2):
        p = tmp_path / f"plan-{i}.png"
        Image.new("RGB", (400, 300), "white").save(p)
        imgs.append(p)
    Image.new("RGB", (400, 300), "red").save(tmp_path / "plan-1-debug.png")
    sh3d = tmp_path / "Skæring Have 10, 8250 Egå.sh3d"
    sh3d.write_bytes(b"PK fake")
    plan = Plan([], [], [], 2.5, 100, units="m")
    return ListingResult("Skæring Have 10, 8250 Egå", tmp_path, sh3d,
                         [FloorResult("Stueplan", imgs[0], True), FloorResult("1. sal", imgs[1], False, "no scale")], plan)


@pytest.fixture
def serve(tmp_path):
    servers = []

    def make(convert, **kw):
        s = Server(0, convert=convert, out_root=tmp_path, **kw)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.shutdown()
        s.server_close()


def _req(server: Server, path: str, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    h = {"Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    with urllib.request.urlopen(urllib.request.Request(server.url.rstrip("/") + path, data, h), timeout=5) as r:
        return r.status, r.headers, r.read()


def _code(server, path, body=None, headers=None) -> int:
    try:
        return _req(server, path, body, headers)[0]
    except urllib.error.HTTPError as e:
        return e.code


def _run(server: Server, url: str = "https://www.estate.dk/villa/1") -> tuple[str, dict]:
    job = json.loads(_req(server, "/api/convert", {"url": url})[2])["job"]
    end = time.monotonic() + 5
    while time.monotonic() < end:
        d = json.loads(_req(server, f"/api/jobs/{job}")[2])
        if d["state"] != "running":
            return job, d
        time.sleep(0.02)
    raise AssertionError("conversion did not finish")


def test_page_is_served(serve):
    s = serve(lambda *a, **k: None)
    assert json.loads(_req(s, "/api/latest")[2]) == {"job": None, "url": None}
    status, headers, body = _req(s, "/")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert b"Convert" in body


def test_shows_result(serve, tmp_path):
    def convert(url, out_root, progress):
        progress("Fetching estate.dk…")
        return _result(tmp_path)

    s = serve(convert)
    job, d = _run(s)
    assert d["state"] == "done" and d["name"] == "Skæring Have 10, 8250 Egå"
    assert d["lines"][0] == "Fetching estate.dk…" and any(line.startswith("Wrote") for line in d["lines"])
    assert [(f["caption"], f["ok"], f["reason"], f["debug"]) for f in d["floors"]] == [
        ("Stueplan", True, "", True), ("1. sal", False, "no scale", False)]
    assert d["sh3d"] == "Skæring Have 10, 8250 Egå.sh3d"

    assert json.loads(_req(s, "/api/latest")[2]) == {"job": job, "url": "https://www.estate.dk/villa/1"}
    later = json.loads(_req(s, f"/api/jobs/{job}?since={d['next']}")[2])
    assert later["lines"] == []

    status, headers, body = _req(s, f"/api/jobs/{job}/image/0")
    assert headers["Content-Type"] == "image/png" and body.startswith(b"\x89PNG")
    assert _code(s, f"/api/jobs/{job}/debug/1") == 404
    assert _code(s, f"/api/jobs/{job}/image/7") == 404
    status, headers, body = _req(s, f"/api/jobs/{job}/sh3d")
    assert body == b"PK fake" and "attachment" in headers["Content-Disposition"]


def test_open_buttons(serve, tmp_path):
    opened = []
    s = serve(lambda url, out_root, progress: _result(tmp_path),
              open_sh3d=lambda p: opened.append(("sh3d", p)), open_dir=lambda p: opened.append(("dir", p)))
    job, _ = _run(s)
    _req(s, f"/api/jobs/{job}/open/sh3d", {})
    _req(s, f"/api/jobs/{job}/open/folder", {})
    assert opened == [("sh3d", tmp_path / "Skæring Have 10, 8250 Egå.sh3d"), ("dir", tmp_path)]


def test_shows_error(serve):
    def convert(url, out_root, progress):
        raise ListingError("No floor plans found on this page.")

    _, d = _run(serve(convert))
    assert d["state"] == "error" and d["lines"][-1] == "No floor plans found on this page."
    assert "floors" not in d


def test_unexpected_error_is_shown_plainly(serve):
    def convert(url, out_root, progress):
        raise RuntimeError("boom")

    _, d = _run(serve(convert))
    assert d["lines"][-1] == "Something went wrong: boom"


def test_one_conversion_at_a_time(serve):
    go = threading.Event()

    def convert(url, out_root, progress):
        go.wait(5)
        raise ListingError("stopped")

    s = serve(convert)
    assert _code(s, "/api/convert", {"url": "https://a.dk/1"}) == 200
    assert _code(s, "/api/convert", {"url": "https://a.dk/2"}) == 409
    go.set()
    assert _code(s, "/api/convert", {"url": ""}) == 400


def test_other_sites_cannot_drive_it(serve):
    s = serve(lambda url, out_root, progress: None)
    port = s.server_address[1]
    assert _code(s, "/api/convert", {"url": "https://a.dk/1"}, {"Origin": "https://evil.example"}) == 403
    assert _code(s, "/", headers={"Host": f"evil.example:{port}"}) == 403
    status = _code(s, "/api/convert", None, {"Content-Type": "text/plain"})  # a GET, so 404 not 403
    assert status == 404
    req = urllib.request.Request(s.url + "api/convert", b'{"url": "https://a.dk/1"}', {"Content-Type": "text/plain"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=5)
    assert e.value.code == 403


def test_sweet_home_3d_shows_centimetres(tmp_path):
    from floorplan.gui import use_centimetres
    prefs = tmp_path / "preferences.xml"
    prefs.write_text('<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n<properties>\n'
                     '<entry key="language">en</entry>\n<entry key="extensibleUnit">INCH</entry>\n</properties>\n')
    use_centimetres(prefs)
    text = prefs.read_text()
    assert '<entry key="extensibleUnit">CENTIMETER</entry>' in text and "INCH" not in text
    assert '<entry key="language">en</entry>' in text

    fresh = tmp_path / "new" / "preferences.xml"
    use_centimetres(fresh)
    assert '<entry key="extensibleUnit">CENTIMETER</entry>' in fresh.read_text()
