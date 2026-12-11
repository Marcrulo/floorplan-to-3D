"""Find the floor plan images on a listing page, one reader per page style.

Checked on 2026-12-11 against one listing per site:
  EDC, home, LokalBolig   schema.org accommodationFloorPlan.layoutImage
  Nybolig, Estate         the "hero-slider-floorplan" image slider (same platform)
  danbolig                the floorplan2d attribute (escaped JSON)
  RealMæglerne            the "blueprint-content" section
"""
from __future__ import annotations

import html
import json
import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from floorplan.listing import PlanImage
from floorplan.listing.fetch import host

LAYOUT_RE = re.compile(r'"layoutImage"\s*:\s*')
NAME_RE = re.compile(r'"name"\s*:\s*"([^"]*)"')
IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)


def _attr(tag: str, name: str) -> str | None:
    m = re.search(rf'\s{name}="([^"]*)"', tag)
    return html.unescape(m.group(1)) if m else None


def _unique(plans: list[PlanImage]) -> list[PlanImage]:
    seen, out = set(), []
    for p in plans:
        if p.url and p.url not in seen:
            seen.add(p.url)
            out.append(p)
    return out


def _image_urls(value) -> list[tuple[str, str | None]]:
    """(url, name) pairs from a layoutImage value: a URL, an ImageObject, or a list of those."""
    if isinstance(value, str):
        return [(value, None)]
    if isinstance(value, dict):
        url = value.get("url") or value.get("contentUrl")
        return [(url, value.get("name") or None)] if isinstance(url, str) else []
    if isinstance(value, list):
        return [pair for v in value for pair in _image_urls(v)]
    return []


def schemaorg_plans(page: str) -> list[PlanImage]:
    decoder = json.JSONDecoder()
    plans = []
    for m in LAYOUT_RE.finditer(page):
        try:
            value, _ = decoder.raw_decode(page, m.end())
        except ValueError:
            continue
        # The FloorPlan's own "name" (e.g. "Carport") precedes the key inside the same object.
        start = page.rfind("{", 0, m.start())
        before = page[start:m.start()] if start >= 0 and "}" not in page[start:m.start()] else ""
        names = NAME_RE.findall(before)
        floor_name = names[-1] if names and names[-1] else None
        plans += [PlanImage(url, name or floor_name) for url, name in _image_urls(value)]
    return _unique(plans)


def _with_query(url: str, **params: str) -> str:
    u = urlparse(url)
    q = dict(parse_qsl(u.query, keep_blank_values=True))
    q.update(params)
    return urlunparse(u._replace(query=urlencode(q)))


def nybolig_plans(page: str) -> list[PlanImage]:
    m = re.search(r'id="hero-slider-floorplan".*?</ul>', page, re.DOTALL)
    if not m:
        return []
    urls = [_attr(tag, "src") for tag in IMG_RE.findall(m.group(0))]
    # Largest size the image service offers, on white (Nybolig defaults to a beige background).
    return _unique([PlanImage(_with_query(u, w="3000", bgcolor="ffffff")) for u in urls if u])


def danbolig_plans(page: str) -> list[PlanImage]:
    plans = []
    for m in re.finditer(r'floorplan2d="([^"]*)"', page):
        try:
            items = json.loads(html.unescape(m.group(1)))
        except ValueError:
            continue
        plans += [PlanImage(i["url"], i.get("description") or None)
                  for i in items if isinstance(i, dict) and isinstance(i.get("url"), str)]
    return _unique(plans)


def realmaeglerne_plans(page: str) -> list[PlanImage]:
    m = re.search(r'class="content-section blueprint-content"(.*?)(?:class="content-section|<!--|$)', page, re.DOTALL)
    if not m:
        return []
    urls = [_attr(tag, "data-src") or _attr(tag, "src") for tag in IMG_RE.findall(m.group(1))]
    return _unique([PlanImage(u) for u in urls if u])


def edc_largest(url: str, page: str) -> str:
    """EDC's plain image URLs answer 404; the page also lists sized copies (<id>_Size1920x1080.jpg). Take the largest."""
    base, dot, ext = url.rpartition(".")
    if not dot:
        return url
    sizes = re.findall(rf"{re.escape(base)}_Size(\d+)x(\d+)\.{re.escape(ext)}", page)
    if not sizes:
        return url
    w, h = max(sizes, key=lambda s: int(s[0]) * int(s[1]))
    return f"{base}_Size{w}x{h}.{ext}"


READERS = {"nybolig.dk": nybolig_plans, "estate.dk": nybolig_plans, "danbolig.dk": danbolig_plans,
           "realmaeglerne.dk": realmaeglerne_plans}


def find_plans(url: str, page: str) -> list[PlanImage]:
    """The floor plans on a listing page: the site's own reader, else schema.org. [] when none are found."""
    h = host(url)
    reader = READERS.get(h)
    plans = (reader(page) if reader else []) or schemaorg_plans(page)
    if h == "edc.dk":
        plans = [PlanImage(edc_largest(p.url, page), p.caption) for p in plans]
    return plans
