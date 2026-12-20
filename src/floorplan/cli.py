"""floorplan2sh3d: convert a floor plan image into a Sweet Home 3D home."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pytesseract

from floorplan.debug import draw_overlay
from floorplan.export_sh3d import write_sh3d
from floorplan.model import Plan
from floorplan.pipeline import analyse
from floorplan.scale import ScaleError

def convert(image_path: str, out_path: str, scale: float | None = None, height: float | None = None,
            debug: bool = False, learned: bool = False) -> Plan:
    """Run the whole pipeline; writes out_path (.sh3d), its .json twin and optionally a -debug.png."""
    plan_px, gray = analyse(image_path, scale, height, learned)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if debug:
        cv2.imwrite(str(out.with_name(out.stem + "-debug.png")), draw_overlay(gray, plan_px))
    plan = plan_px.to_metres()
    out.with_suffix(".json").write_text(plan.to_json(), encoding="utf-8")
    write_sh3d(plan, str(out))
    return plan


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
TESSERACT_HINT = "Install Tesseract with Danish support, e.g. on Ubuntu: sudo apt install tesseract-ocr tesseract-ocr-dan"


def _convert_one(image: Path, out: Path, args: argparse.Namespace) -> bool:
    """Convert one image, print a summary or an error; returns True on success."""
    try:
        plan = convert(str(image), str(out), args.scale, args.height, args.debug, args.learned)
    except (ScaleError, FileNotFoundError, ValueError) as e:
        print(f"floorplan2sh3d: {image.name}: {e}", file=sys.stderr)
        return False
    kinds = [o.kind for o in plan.openings]
    print(f"Wrote {out}: {len(plan.walls)} walls, {kinds.count('door') + kinds.count('double_door')} doors, "
          f"{kinds.count('window')} windows, rooms: {', '.join(r.name for r in plan.rooms) or 'none'}; "
          f"scale {plan.scale_px_per_m:.1f} px/m, wall height {plan.wall_height:.2f} m"
          + (f"; floors: {', '.join(lb.text for lb in plan.labels)}" if plan.labels else ""))
    return True


def _convert_link(args: argparse.Namespace) -> int:
    """floorplan2sh3d <link>: every floor plan of the listing into plans/out/<address>/<address>.sh3d."""
    from floorplan.listing import ListingError
    from floorplan.listing.convert import convert_listing, describe
    try:
        result = convert_listing(args.image, Path(args.output or "plans/out"), args.height,
                                 progress=lambda m: print(m, file=sys.stderr))
    except ListingError as e:
        print(f"floorplan2sh3d: {e}", file=sys.stderr)
        return 2
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError) as e:
        print(f"floorplan2sh3d: text recognition failed ({e}).\n" + TESSERACT_HINT, file=sys.stderr)
        return 2
    print("\n".join(describe(result)))
    return 0 if result.sh3d else 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="floorplan2sh3d", description=__doc__)
    ap.add_argument("image", help="floor plan image (PNG/JPEG), a folder of them, or a link to a listing")
    ap.add_argument("-o", "--output", help="output .sh3d (default: next to the image); "
                                           "for a folder, the output folder, one subfolder per image (default: <folder>/out)")
    ap.add_argument("--scale", type=float, help="pixels per metre (skips reading the scale from the labels)")
    ap.add_argument("--height", type=float, help="wall height in metres (default: from the 'H : x,xx' label, else 2.5)")
    ap.add_argument("--learned", action="store_true",
                    help="walls, doors, windows and rooms from the learned model (needs PyTorch and models/seg.pt)")
    ap.add_argument("--debug", action="store_true", help="also write <output>-debug.png showing what was detected")
    args = ap.parse_args(argv)
    if args.image.strip().startswith(("http://", "https://", "www.")):
        return _convert_link(args)

    src = Path(args.image)
    if src.is_dir():
        out_root = Path(args.output or src / "out")
        jobs = [(img, out_root / img.stem / (img.stem + ".sh3d"))
                for img in sorted(src.iterdir()) if img.is_file() and img.suffix.lower() in IMAGE_SUFFIXES]
        if not jobs:
            print(f"floorplan2sh3d: no images (PNG/JPEG) in {src}", file=sys.stderr)
            return 2
    else:
        jobs = [(src, Path(args.output or src.with_suffix(".sh3d")))]

    try:
        ok = sum(_convert_one(img, out, args) for img, out in jobs)
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError) as e:
        print(f"floorplan2sh3d: text recognition failed ({e}).\n" + TESSERACT_HINT, file=sys.stderr)
        return 2
    if src.is_dir():
        print(f"Converted {ok} of {len(jobs)} images into {out_root}")
    return 0 if ok == len(jobs) else 2


if __name__ == "__main__":
    sys.exit(main())
