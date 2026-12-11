"""The home's address from a listing page, as a name for its files."""
from __future__ import annotations

import html
import json
import re
from urllib.parse import unquote, urlparse

ADDRESS_RE = re.compile(r'\{[^{}]*"streetAddress"[^{}]*\}')
TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
OG_TITLE_RE = re.compile(r'<meta[^>]+property="og:title"[^>]+content="([^"]*)"', re.IGNORECASE)


def _titles(page: str) -> list[str]:
    found = [m.group(1) for m in (TITLE_RE.search(page), OG_TITLE_RE.search(page)) if m]
    return [re.sub(r"\s+", " ", html.unescape(t)).strip() for t in found]


def _addresses(page: str) -> list[dict]:
    out = []
    for m in ADDRESS_RE.finditer(page):
        try:
            d = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(d.get("streetAddress"), str) and d["streetAddress"].strip():
            out.append(d)
    return out


def _city_from_titles(postcode: str, titles: list[str]) -> str | None:
    for t in titles:
        m = re.search(rf"\b{re.escape(postcode)}\s+(.+?)(?:\s+-\s|\s+til\b|\s*\||,|$)", t)
        if m and m.group(1).strip():
            return m.group(1).strip()
    return None


def listing_address(page: str) -> str | None:
    """'<street>, <postcode> <city>' from the page's structured address data, or None."""
    titles = _titles(page)
    candidates = _addresses(page)
    if not candidates:
        return None
    lowered = [t.lower() for t in titles]
    a = next((c for c in candidates if any(c["streetAddress"].split(",")[0].strip().lower() in t for t in lowered)),
             candidates[0])
    postcode = str(a.get("postalCode") or "").strip()
    street = a["streetAddress"]
    if postcode and postcode in street:
        street = street[:street.index(postcode)]
    street = re.sub(r"[\s,]+$", "", street).strip()
    city = (a.get("addressLocality") or (postcode and _city_from_titles(postcode, titles))
            or a.get("addressRegion") or "")
    place = " ".join(p for p in (postcode, str(city).strip()) if p)
    return f"{street}, {place}" if place else street


def safe_name(name: str) -> str:
    """Usable as a file and folder name: no path separators, single spaces, never "." or ".." or hidden."""
    name = re.sub(r"\s+", " ", name.replace("/", "-").replace("\\", "-")).strip().lstrip(". ")
    return name or "listing"


def name_from_url(url: str) -> str:
    """Fallback name: the last two parts of the link's path, or the site's name."""
    parts = [unquote(p) for p in urlparse(url).path.split("/") if p]
    return " ".join(parts[-2:]) if parts else (urlparse(url).hostname or "listing")
