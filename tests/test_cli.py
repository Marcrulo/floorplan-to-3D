from dataclasses import replace

import cv2

from floorplan.cli import main
from floorplan.model import Plan
from synth import BOX_PLAN, render


def test_cli_scale_error_without_labels(tmp_path, capsys):
    img = tmp_path / "p.png"
    cv2.imwrite(str(img), render(replace(BOX_PLAN, labels=[])))
    assert main([str(img), "-o", str(tmp_path / "p.sh3d")]) == 2
    assert "--scale" in capsys.readouterr().err


def test_cli_with_explicit_scale_and_height(tmp_path):
    img = tmp_path / "p.png"
    cv2.imwrite(str(img), render(replace(BOX_PLAN, labels=[])))
    assert main([str(img), "-o", str(tmp_path / "p.sh3d"), "--scale", "100", "--height", "2.4", "--debug"]) == 0
    plan = Plan.from_json((tmp_path / "p.json").read_text(encoding="utf-8"))
    assert plan.units == "m" and plan.wall_height == 2.4
    assert (tmp_path / "p.sh3d").exists() and (tmp_path / "p-debug.png").exists()


def test_cli_default_output_next_to_image(tmp_path):
    img = tmp_path / "plan.png"
    cv2.imwrite(str(img), render(BOX_PLAN))
    assert main([str(img)]) == 0
    assert (tmp_path / "plan.sh3d").exists() and (tmp_path / "plan.json").exists()


def test_cli_missing_image(tmp_path, capsys):
    assert main([str(tmp_path / "nope.png")]) == 2
    assert "nope.png" in capsys.readouterr().err


def test_cli_creates_missing_output_folder(tmp_path):
    img = tmp_path / "p.png"
    cv2.imwrite(str(img), render(BOX_PLAN))
    out = tmp_path / "new" / "dir" / "p.sh3d"
    assert main([str(img), "-o", str(out), "--debug"]) == 0
    assert out.exists() and out.with_suffix(".json").exists()


def test_cli_missing_tesseract_gives_install_hint(tmp_path, capsys, monkeypatch):
    import pytesseract

    monkeypatch.setattr(pytesseract.pytesseract, "tesseract_cmd", str(tmp_path / "no-tesseract"))
    img = tmp_path / "p.png"
    cv2.imwrite(str(img), render(BOX_PLAN))
    assert main([str(img)]) == 2
    err = capsys.readouterr().err
    assert "tesseract-ocr-dan" in err


def test_cli_folder_converts_every_image_into_out(tmp_path, capsys):
    cv2.imwrite(str(tmp_path / "a.png"), render(BOX_PLAN))
    cv2.imwrite(str(tmp_path / "b.jpg"), render(BOX_PLAN), [cv2.IMWRITE_JPEG_QUALITY, 100])
    (tmp_path / "notes.txt").write_text("not an image")
    assert main([str(tmp_path), "--debug"]) == 0
    out = tmp_path / "out"
    for stem in ("a", "b"):
        assert (out / stem / f"{stem}.sh3d").exists() and (out / stem / f"{stem}.json").exists()
        assert (out / stem / f"{stem}-debug.png").exists()
    assert not (out / "notes").exists()
    assert "2 of 2" in capsys.readouterr().out


def test_cli_folder_with_output_folder(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), render(BOX_PLAN))
    assert main([str(tmp_path), "-o", str(tmp_path / "results")]) == 0
    assert (tmp_path / "results" / "a" / "a.sh3d").exists()


def test_cli_folder_keeps_going_after_a_failure(tmp_path, capsys):
    cv2.imwrite(str(tmp_path / "bad.png"), render(replace(BOX_PLAN, labels=[])))
    cv2.imwrite(str(tmp_path / "good.png"), render(BOX_PLAN))
    assert main([str(tmp_path)]) == 2
    assert (tmp_path / "out" / "good" / "good.sh3d").exists()
    captured = capsys.readouterr()
    assert "bad.png" in captured.err and "1 of 2" in captured.out


def test_cli_empty_folder(tmp_path, capsys):
    assert main([str(tmp_path)]) == 2
    assert "no images" in capsys.readouterr().err


def test_analyse_returns_pixel_plan_and_grey_image(tmp_path):
    from floorplan.cli import analyse
    img = tmp_path / "p.png"
    cv2.imwrite(str(img), render(BOX_PLAN))
    plan, gray = analyse(str(img))
    assert plan.units == "px" and len(plan.walls) >= 4 and plan.wall_height == 2.3
    assert gray.ndim == 2


def test_cli_link(tmp_path, monkeypatch, capsys):
    from floorplan.listing import fetch
    from test_listing_convert import ESTATE, GOOD, FakeWeb, estate_page
    monkeypatch.setattr(fetch, "http_get", FakeWeb({ESTATE: estate_page(1), "https://estate.mindworking.eu/p1": GOOD}))
    assert main([ESTATE, "-o", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Skæring Have 10, 8250 Egå" in out and "Wrote " in out
    assert (tmp_path / "Skæring Have 10, 8250 Egå" / "Skæring Have 10, 8250 Egå.sh3d").exists()


def test_cli_link_error(tmp_path, monkeypatch, capsys):
    from floorplan.listing import fetch
    from test_listing_convert import ESTATE, FakeWeb
    monkeypatch.setattr(fetch, "http_get", FakeWeb({ESTATE: "<html></html>"}))
    assert main(["www.estate.dk/villa/8250/skaeringhave/n270109/n2701090001082", "-o", str(tmp_path)]) == 2
    assert "No floor plans found" in capsys.readouterr().err
