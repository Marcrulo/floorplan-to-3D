"""Saving downloaded plan images (SVG rendered to PNG), and spotting floor plans among a page's pictures."""
from __future__ import annotations

import html
import io
import re
from pathlib import Path
from urllib.parse import urljoin

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from floorplan.image import wall_mask
from floorplan.listing import ListingError
from floorplan.listing.fetch import Response

SVG_WIDTH_PX = 3000
MAX_CANDIDATES = 60
IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
OG_IMAGE_RE = re.compile(r'<meta[^>]+property="og:image"[^>]+content="([^"]*)"', re.IGNORECASE)
QUOTED_IMAGE_RE = re.compile(r"""["'](https?://[^"'\s]+?\.(?:jpe?g|png|webp|svg)(?:\?[^"'\s]*)?)["']""", re.IGNORECASE)


def _is_svg(r: Response) -> bool:
    head = r.body[:200].lstrip()
    return "svg" in r.content_type.lower() or head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in r.body[:2000])


def _render_svg(svg: bytes) -> Image.Image:
    import gi  # system PyGObject; the venv sees it through system site-packages
    gi.require_version("Rsvg", "2.0")
    import cairo
    from gi.repository import Rsvg

    handle = Rsvg.Handle.new_from_data(svg)
    ok, w, h = handle.get_intrinsic_size_in_pixels()
    if not ok or not w or not h:
        dims = handle.get_intrinsic_dimensions()
        w, h = dims.out_viewbox.width, dims.out_viewbox.height
    out_w, out_h = SVG_WIDTH_PX, max(1, round(h * SVG_WIDTH_PX / w))
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, out_w, out_h)
    ctx = cairo.Context(surface)
    ctx.set_source_rgb(1, 1, 1)
    ctx.paint()
    viewport = Rsvg.Rectangle()
    viewport.x, viewport.y, viewport.width, viewport.height = 0, 0, out_w, out_h
    handle.render_document(ctx, viewport)
    buf = io.BytesIO()
    surface.write_to_png(buf)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def save_image(r: Response, dest: Path) -> Path:
    """Write the downloaded image as PNG at dest.png (SVG rendered on white, transparency flattened on white)."""
    out = dest.with_suffix(".png")
    if _is_svg(r):
        try:
            img = _render_svg(r.body)
        except Exception as e:  # GLib errors for broken SVG files
            raise ListingError(f"Could not render the SVG drawing {r.url}: {e}") from e
    else:
        try:
            img = Image.open(io.BytesIO(r.body))
            img.load()
        except (UnidentifiedImageError, OSError) as e:
            raise ListingError(f"Not an image: {r.url}") from e
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            img = Image.new("RGB", rgba.size, "white")
            img.paste(rgba, mask=rgba.getchannel("A"))
        else:
            img = img.convert("RGB")
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, "PNG")
    return out


def looks_like_plan(img_bgr: np.ndarray) -> bool:
    """A floor plan drawing: big enough, nearly colourless, mostly light, with a moderate amount of thick dark lines."""
    h, w = img_bgr.shape[:2]
    if max(h, w) < 600:
        return False
    if cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[:, :, 1].mean() >= 40:
        return False
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if (gray > 200).mean() < 0.5:
        return False
    try:
        mask, _ = wall_mask(gray)
    except ValueError:
        return False
    return 0.003 <= mask.mean() <= 0.25


def candidate_images(url: str, page: str) -> list[str]:
    """Every image a page references (og:image, <img> src/data-src/srcset, image URLs in its data), at most 60."""
    found: list[str] = [m.group(1) for m in OG_IMAGE_RE.finditer(page)]
    for tag in IMG_RE.findall(page):
        for attr in ("src", "data-src"):
            if m := re.search(rf'\s{attr}="([^"]*)"', tag):
                found.append(m.group(1))
        if m := re.search(r'\ssrcset="([^"]*)"', tag):
            found += [part.split()[0] for part in m.group(1).split(",") if part.strip()]
    found += QUOTED_IMAGE_RE.findall(page)
    out: list[str] = []
    for u in found:
        u = urljoin(url, html.unescape(u.strip()))
        if u.startswith("http") and u not in out:
            out.append(u)
    return out[:MAX_CANDIDATES]
