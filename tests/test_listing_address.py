import json

import pytest

from floorplan.listing.address import listing_address, name_from_url, safe_name


def _page(title: str, *addresses: dict, og_title: str | None = None) -> str:
    og = f'<meta property="og:title" content="{og_title}" />' if og_title else ""
    blocks = "".join(f'<script>{{"x": 1, "address": {json.dumps(a, ensure_ascii=False)}}}</script>' for a in addresses)
    return f"<html><head><title>{title}</title>{og}</head><body>{blocks}</body></html>"


def _addr(street, postcode=None, locality=None, region=None):
    a = {"@type": "PostalAddress", "streetAddress": street}
    if postcode:
        a["postalCode"] = postcode
    if locality:
        a["addressLocality"] = locality
    if region:
        a["addressRegion"] = region
    return a


@pytest.mark.parametrize("page, expected", [
    (_page("Til salg - Birkevænget 10, Lindved, 7100 Vejle - Nybolig", _addr("Birkevænget 10", "7100", "Vejle")),
     "Birkevænget 10, 7100 Vejle"),
    (_page("Villa til salg: Udsigten 13, 2980 Kokkedal", _addr("Niverød Kongevej 5", "2990", "Nivå"),
           _addr("Udsigten 13", "2980", "Kokkedal")),
     "Udsigten 13, 2980 Kokkedal"),
    (_page("Venslevvej 7A, Hyllested - Villa til Salg | danbolig", _addr("Venslevvej 7A, Hyllested", "4261", "Dalmose")),
     "Venslevvej 7A, Hyllested, 4261 Dalmose"),
    (_page("Jakob Knudsens Vej 24, 7400 Herning til salg",
           _addr("Jakob Knudsens Vej 24, 7400 Herning", "7400", "Herning")),
     "Jakob Knudsens Vej 24, 7400 Herning"),
    (_page("Pilevej 22, Struer - Villa til salg", _addr("Pilevej 22", "7600", region="Struer")),
     "Pilevej 22, 7600 Struer"),
    (_page("135-0651 Bovang 6 - CHARMERENDE VILLA - RealMæglerne", _addr("Bovang 6, ", "2660"),
           og_title="Bovang 6, , 2660 Brøndby Strand"),
     "Bovang 6, 2660 Brøndby Strand"),
    (_page("Forside"), None),
])
def test_listing_address(page, expected):
    assert listing_address(page) == expected


def test_html_escaped_title():
    page = _page("Til salg - Birkev&#230;nget 10, 7100 Vejle - Nybolig", _addr("Birkevænget 10", "7100", "Vejle"))
    assert listing_address(page) == "Birkevænget 10, 7100 Vejle"


def test_safe_name():
    assert safe_name("Vestergade 12, 2. th/tv, 8000 Aarhus") == "Vestergade 12, 2. th-tv, 8000 Aarhus"
    assert safe_name("  a   b\\c ") == "a b-c"
    assert safe_name("  ") == "listing"


def test_name_from_url():
    assert name_from_url("https://x.dk/bolig/villa/7400/jakob-knudsens-vej-24/45-X0002469") == \
        "jakob-knudsens-vej-24 45-X0002469"
    assert name_from_url("https://x.dk/") == "x.dk"


def test_safe_name_never_a_relative_path():
    assert safe_name("..") == "listing" and safe_name(".") == "listing" and safe_name(" ... ") == "listing"
    assert safe_name(".hidden") == "hidden"
