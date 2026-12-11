"""Plain HTTP for listing pages and images (no browser, no getting around bot checks)."""
from __future__ import annotations

import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlparse

from floorplan.listing import ListingError

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36"
AGGREGATORS = ("boligsiden.dk", "boliga.dk")


@dataclass
class Response:
    url: str  # final URL, after redirects
    status: int
    content_type: str
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


def host(url: str) -> str:
    h = urlparse(url).hostname or ""
    return h[4:] if h.startswith("www.") else h


def http_get(url: str, timeout: float = 30) -> Response:
    """GET url, following redirects. HTTP error pages come back as a Response; network failures raise ListingError."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "da,en;q=0.8"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return Response(r.geturl(), r.status, r.headers.get("Content-Type", ""), r.read())
    except urllib.error.HTTPError as e:
        return Response(e.geturl() or url, e.code, e.headers.get("Content-Type", "") if e.headers else "", e.read())
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        reason = getattr(e, "reason", e)
        raise ListingError(f"Could not reach {host(url) or url}: {reason}") from e


def is_bot_check(r: Response) -> bool:
    """Cloudflare's "checking you are human" page, which Boligsiden and Boliga show to scripts."""
    return r.status in (403, 503) and (b"challenges.cloudflare.com" in r.body or b"Just a moment" in r.body)
