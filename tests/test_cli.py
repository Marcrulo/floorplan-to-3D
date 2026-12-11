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
