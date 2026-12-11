"""From a listing link to one Sweet Home 3D file with every floor plan of the home side by side."""
from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2

from floorplan.debug import draw_overlay
from floorplan.export_sh3d import write_sh3d
from floorplan.listing import ListingError
from floorplan.listing import fetch
from floorplan.listing.address import listing_address, name_from_url, safe_name
from floorplan.listing.fetch import AGGREGATORS, Response, host, is_bot_check
from floorplan.listing.images import candidate_images, looks_like_plan, save_image
from floorplan.listing.readers import find_plans
from floorplan.merge import merge_side_by_side
from floorplan.model import Plan
from floorplan.pipeline import analyse
from floorplan.scale import ScaleError

SITE_NAMES = {"boligsiden.dk": "Boligsiden", "boliga.dk": "Boliga"}


@dataclass
class FloorResult:
    caption: str          # the site's caption, or "Plan N"
    image: Path | None    # plan-N.png; None when the download failed
    ok: bool
    reason: str = ""      # why it was skipped


@dataclass
class ListingResult:
    name: str
    folder: Path
    sh3d: Path | None     # None when no floor converted
    floors: list[FloorResult]
    plan: Plan | None = None
    note: str = ""        # e.g. "Boligsiden link: using the agent's page <url>"


def _clean_link(url: str) -> str:
    url = url.strip()
    return url if url.startswith(("http://", "https://")) else "https://" + url


def _blocked(site_host: str) -> ListingError:
    site = SITE_NAMES.get(site_host, site_host)
    return ListingError(f"{site} doesn't allow automatic downloads. Open the listing on {site}, click through to the "
                        f"estate agent's page, and paste that link instead.")


def _is_image(r: Response) -> bool:
    return r.status == 200 and (r.content_type.startswith("image/") or r.body[:5] in (b"<?xml", b"<svg "))


def _fallback(page: Response, get: Callable[[str], Response]) -> list[tuple[str | None, Response]]:
    """Download every image the page references and keep the ones that look like floor plans."""
    found = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, url in enumerate(candidate_images(page.url, page.text)):
            try:
                r = get(url)
            except ListingError:
                continue
            if not _is_image(r):
                continue
            try:
                img = cv2.imread(str(save_image(r, Path(tmp) / f"c{i}")))
            except ListingError:
                continue
            if img is not None and looks_like_plan(img):
                found.append((None, r))
    return found


def convert_listing(url: str, out_root: Path = Path("plans/out"), height: float | None = None,
                    progress: Callable[[str], None] = lambda m: None,
                    get: Callable[[str], Response] | None = None) -> ListingResult:
    get = get or fetch.http_get
    url = _clean_link(url)
    first_host = host(url)
    progress(f"Fetching {first_host}…")
    page = get(url)
    if is_bot_check(page):
        raise _blocked(first_host)
    note = ""
    if first_host in AGGREGATORS:
        if host(page.url) in AGGREGATORS:
            raise _blocked(first_host)
        note = f"{SITE_NAMES[first_host]} link: using the agent's page {page.url}"
        progress(note)
    if page.status != 200:
        raise ListingError(f"The page could not be opened (HTTP {page.status}).")

    sources: list[tuple[str | None, str | Response]] = [(p.caption, p.url) for p in find_plans(page.url, page.text)]
    if not sources:
        progress("No known floor plan section; looking through all pictures on the page…")
        sources = list(_fallback(page, get))
    if not sources:
        raise ListingError("No floor plans found on this page.")
    progress(f"Found {len(sources)} floor plan{'s' if len(sources) != 1 else ''}")

    name = safe_name(listing_address(page.text) or name_from_url(page.url))
    out_root = Path(out_root)
    folder = out_root / name
    if folder.resolve().parent != out_root.resolve():  # safe_name prevents this; never delete outside out_root
        raise ListingError(f"Unusable name for this home: {name!r}")
    if folder.exists():
        shutil.rmtree(folder)  # a re-run replaces this home's folder, nothing else
    folder.mkdir(parents=True)

    floors: list[FloorResult] = []
    converted: list[tuple[Plan, str]] = []
    for i, (caption, src) in enumerate(sources, start=1):
        caption = caption or f"Plan {i}"
        progress(f"Converting plan {i} of {len(sources)}…")
        try:
            r = src if isinstance(src, Response) else get(src)
        except ListingError as e:
            floors.append(FloorResult(caption, None, False, str(e)))
            continue
        if not _is_image(r):
            floors.append(FloorResult(caption, None, False, f"download failed (HTTP {r.status})"))
            continue
        try:
            image = save_image(r, folder / f"plan-{i}")
        except ListingError as e:
            floors.append(FloorResult(caption, None, False, str(e)))
            continue
        try:
            plan_px, gray = analyse(str(image), height=height)
        except (ScaleError, ValueError) as e:
            floors.append(FloorResult(caption, image, False, str(e)))
            continue
        cv2.imwrite(str(folder / f"plan-{i}-debug.png"), draw_overlay(gray, plan_px))
        converted.append((plan_px.to_metres(), caption))
        floors.append(FloorResult(caption, image, True))

    if not converted:
        return ListingResult(name, folder, None, floors, None, note)
    plan = merge_side_by_side(converted)
    sh3d = folder / f"{name}.sh3d"
    sh3d.with_suffix(".json").write_text(plan.to_json(), encoding="utf-8")
    write_sh3d(plan, str(sh3d))
    progress(f"Wrote {sh3d}")
    return ListingResult(name, folder, sh3d, floors, plan, note)


def describe(result: ListingResult) -> list[str]:
    """What happened, as lines for the window and the command line."""
    lines = [result.note] if result.note else []
    lines.append(result.name)
    lines += [f"✓ {f.caption}" if f.ok else f"✗ {f.caption}: {f.reason}" for f in result.floors]
    if result.sh3d is None or result.plan is None:
        lines.append("No floor plan could be converted.")
        return lines
    p = result.plan
    kinds = [o.kind for o in p.openings]
    n = sum(f.ok for f in result.floors)
    lines.append(f"Wrote {result.sh3d}: {n} floor{'s' if n != 1 else ''}, {len(p.walls)} walls, "
                 f"{kinds.count('door') + kinds.count('double_door')} doors, {kinds.count('window')} windows, "
                 f"rooms: {', '.join(r.name for r in p.rooms) or 'none'}")
    return lines
