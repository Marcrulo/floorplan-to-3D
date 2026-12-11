import io

import cv2
import numpy as np
import pytest
from PIL import Image

from floorplan.listing import ListingError
from floorplan.listing.fetch import Response
from floorplan.listing.images import candidate_images, looks_like_plan, save_image
from synth import BOX_PLAN, render


def _bytes(fmt: str, size=(300, 200), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, "white").save(buf, fmt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt, ctype", [("PNG", "image/png"), ("JPEG", "image/jpeg")])
def test_save_png_and_jpeg(tmp_path, fmt, ctype):
    out = save_image(Response("https://x/p", 200, ctype, _bytes(fmt)), tmp_path / "plan-1")
    assert out == tmp_path / "plan-1.png"
    with Image.open(out) as im:
        assert im.format == "PNG" and im.size == (300, 200)


def test_transparent_png_goes_on_white(tmp_path):
    out = save_image(Response("https://x/p", 200, "image/png", _transparent()), tmp_path / "t")
    with Image.open(out) as im:
        assert im.mode == "RGB" and im.getpixel((0, 0)) == (255, 255, 255)


def _transparent() -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (50, 50), (0, 0, 0, 0)).save(buf, "PNG")
    return buf.getvalue()


SVG = (b"<?xml version='1.0'?><svg xmlns='http://www.w3.org/2000/svg' width='100mm' height='50mm' "
       b"viewBox='0 0 100 50'><rect x='40' y='20' width='20' height='10' fill='black'/></svg>")


def test_save_svg_renders_white_background(tmp_path):
    out = save_image(Response("https://x/p.svg", 200, "image/svg+xml", SVG), tmp_path / "plan-1")
    with Image.open(out) as im:
        assert im.size[0] == 3000
        assert im.convert("L").getpixel((5, 5)) == 255
        assert im.convert("L").getpixel((1500, im.size[1] // 2)) < 50


def test_not_an_image(tmp_path):
    with pytest.raises(ListingError, match="Not an image"):
        save_image(Response("https://x/p", 200, "text/html", b"<html>nope</html>"), tmp_path / "p")


def test_looks_like_plan():
    assert looks_like_plan(render(BOX_PLAN))
    noise = np.random.default_rng(0).integers(0, 255, (800, 1200, 3), np.uint8)
    assert not looks_like_plan(noise)
    assert not looks_like_plan(np.full((800, 1200, 3), 255, np.uint8))
    assert not looks_like_plan(cv2.resize(render(BOX_PLAN), (300, 200)))  # too small to read


def test_candidate_images():
    page = ('<meta property="og:image" content="https://cdn.x.dk/og.jpg" />'
            '<img src="/media/a.jpg"><img data-src="https://cdn.x.dk/b.png">'
            '<img srcset="https://cdn.x.dk/c.webp 500w, https://cdn.x.dk/c2.webp 1000w">'
            '<script>{"plan":"https://cdn.x.dk/d.svg"}</script><img src="/media/a.jpg">')
    urls = candidate_images("https://www.x.dk/bolig/1", page)
    assert urls == ["https://cdn.x.dk/og.jpg", "https://www.x.dk/media/a.jpg", "https://cdn.x.dk/b.png",
                    "https://cdn.x.dk/c.webp", "https://cdn.x.dk/c2.webp", "https://cdn.x.dk/d.svg"]
    many = "".join(f'<img src="/i{i}.jpg">' for i in range(100))
    assert len(candidate_images("https://www.x.dk/", many)) == 60
