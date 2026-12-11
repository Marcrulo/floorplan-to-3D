"""floorplan2sh3d: convert a floor plan image into a Sweet Home 3D home."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pytesseract

from floorplan.debug import draw_overlay
from floorplan.export_sh3d import write_sh3d
from floorplan.image import load_gray, normalize_resolution, wall_mask
from floorplan.model import Plan
from floorplan.ocr import parse_labels, read_words
from floorplan.openings import detect_openings
from floorplan.rooms import detect_rooms
from floorplan.scale import ScaleError, estimate_scale
from floorplan.walls import vectorize_walls

DEFAULT_HEIGHT_M = 2.5


def convert(image_path: str, out_path: str, scale: float | None = None, height: float | None = None,
            debug: bool = False) -> Plan:
    """Run the whole pipeline; writes out_path (.sh3d), its .json twin and optionally a -debug.png."""
    gray, factor = normalize_resolution(load_gray(image_path))
    mask, t = wall_mask(gray)
    labels = parse_labels(read_words(gray, mask))
    # --scale is given in pixels of the original image
    px_per_m = scale * factor if scale else estimate_scale(mask, labels.lengths)
    walls, openings = detect_openings(gray, mask, vectorize_walls(mask, t), t, px_per_m)
    rooms = detect_rooms(mask, walls, labels.names, px_per_m)
    wall_height = height or labels.height_m or DEFAULT_HEIGHT_M
    plan_px = Plan(walls, openings, rooms, wall_height, px_per_m, "px", str(image_path))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if debug:
        cv2.imwrite(str(out.with_name(out.stem + "-debug.png")), draw_overlay(gray, plan_px))
    plan = plan_px.to_metres()
    out.with_suffix(".json").write_text(plan.to_json(), encoding="utf-8")
    write_sh3d(plan, str(out))
    return plan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="floorplan2sh3d", description=__doc__)
    ap.add_argument("image", help="floor plan image (PNG/JPEG)")
    ap.add_argument("-o", "--output", help="output .sh3d (default: next to the image)")
    ap.add_argument("--scale", type=float, help="pixels per metre (skips reading the scale from the labels)")
    ap.add_argument("--height", type=float, help="wall height in metres (default: from the 'H : x,xx' label, else 2.5)")
    ap.add_argument("--debug", action="store_true", help="also write <output>-debug.png showing what was detected")
    args = ap.parse_args(argv)

    out = args.output or str(Path(args.image).with_suffix(".sh3d"))
    try:
        plan = convert(args.image, out, args.scale, args.height, args.debug)
    except (ScaleError, FileNotFoundError, ValueError) as e:
        print(f"floorplan2sh3d: {e}", file=sys.stderr)
        return 2
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError) as e:
        print(f"floorplan2sh3d: text recognition failed ({e}).\n"
              "Install Tesseract with Danish support, e.g. on Ubuntu: sudo apt install tesseract-ocr tesseract-ocr-dan",
              file=sys.stderr)
        return 2
    kinds = [o.kind for o in plan.openings]
    print(f"Wrote {out}: {len(plan.walls)} walls, {kinds.count('door') + kinds.count('double_door')} doors, "
          f"{kinds.count('window')} windows, rooms: {', '.join(r.name for r in plan.rooms) or 'none'}; "
          f"scale {plan.scale_px_per_m:.1f} px/m, wall height {plan.wall_height:.2f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
