"""Render synthetic floor plans with known geometry, in the style of Danish listing plans."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from floorplan.model import Pt
from floorplan.ocr import Word

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


@dataclass
class SynthPlan:
    walls: list[tuple[Pt, Pt]]
    doors: list[tuple[Pt, Pt, str]]  # (hinge a, b, "single" | "double"), on a wall centre line
    windows: list[tuple[Pt, Pt]]
    labels: list[tuple[Pt, str]]
    px_per_m: float
    thickness_m: float = 0.15
    # "classic": black walls, quarter-circle door swings, windows as three thin lines.
    # "leaf": red walls, doors as a 45-degree leaf with a thin grey arc, windows as a grey band with thin
    # grey frame lines (home.dk's plans).
    style: str = "classic"


def _origin(plan: SynthPlan) -> Pt:
    pts = [p for w in plan.walls for p in w]
    return (min(p[0] for p in pts), min(p[1] for p in pts))


def to_px(plan: SynthPlan, p: Pt, margin_m: float = 1.0) -> Pt:
    ox, oy = _origin(plan)
    return ((p[0] - ox + margin_m) * plan.px_per_m, (p[1] - oy + margin_m) * plan.px_per_m)


def word_at(plan: SynthPlan, p: Pt, text: str) -> Word:
    x, y = to_px(plan, p)
    return Word(text, (int(x) - 20, int(y) - 10, 40, 20), 95)


def _rect(a: Pt, b: Pt, half_w: float, ext: float) -> np.ndarray:
    ux, uy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(ux, uy)
    ux, uy = ux / L, uy / L
    nx, ny = -uy, ux
    a2 = (a[0] - ux * ext, a[1] - uy * ext)
    b2 = (b[0] + ux * ext, b[1] + uy * ext)
    pts = [(a2[0] + nx * half_w, a2[1] + ny * half_w), (b2[0] + nx * half_w, b2[1] + ny * half_w),
           (b2[0] - nx * half_w, b2[1] - ny * half_w), (a2[0] - nx * half_w, a2[1] - ny * half_w)]
    return np.round(np.array(pts)).astype(np.int32)


def _arc(img: np.ndarray, c: Pt, r: float, u: Pt, n: Pt) -> None:
    pts = [(c[0] + r * (math.cos(t) * u[0] + math.sin(t) * n[0]), c[1] + r * (math.cos(t) * u[1] + math.sin(t) * n[1]))
           for t in np.linspace(0, math.pi / 2, 60)]
    cv2.polylines(img, [np.round(np.array(pts)).astype(np.int32)], False, (0, 0, 0), 1)
    end = pts[-1]
    cv2.line(img, (round(c[0]), round(c[1])), (round(end[0]), round(end[1])), (0, 0, 0), 1)


LEAF_GREY = (130, 130, 130)
LEAF_DARK = (45, 45, 45)
RED = (0, 0, 255)


def _leaf_door(img: np.ndarray, h: Pt, L: float, u: Pt, n: Pt, ppm: float) -> None:
    """A door leaf opened 45 degrees from hinge h, and the thin arc from the far jamb to the leaf tip."""
    th = np.linspace(0, math.pi / 4, 40)
    pts = [(h[0] + L * (math.cos(a) * u[0] + math.sin(a) * n[0]), h[1] + L * (math.cos(a) * u[1] + math.sin(a) * n[1]))
           for a in th]
    cv2.polylines(img, [np.round(np.array(pts)).astype(np.int32)], False, LEAF_GREY, 1, cv2.LINE_AA)
    tip = pts[-1]
    cv2.line(img, (round(h[0]), round(h[1])), (round(tip[0]), round(tip[1])), LEAF_DARK, max(2, round(0.05 * ppm)))


def _band_window(img: np.ndarray, pa: Pt, pb: Pt, t: float) -> None:
    """Grey band over the outer half of the wall, thin grey frame lines over the inner half."""
    L = math.dist(pa, pb)
    u = ((pb[0] - pa[0]) / L, (pb[1] - pa[1]) / L)
    n = (-u[1], u[0])
    mid_a, mid_b = (pa[0] - n[0] * t / 4, pa[1] - n[1] * t / 4), (pb[0] - n[0] * t / 4, pb[1] - n[1] * t / 4)
    cv2.fillConvexPoly(img, _rect(mid_a, mid_b, t / 4, 0), LEAF_GREY)
    for off in (t / 4, t / 2 - 1):
        p0 = (pa[0] + n[0] * off, pa[1] + n[1] * off)
        p1 = (pb[0] + n[0] * off, pb[1] + n[1] * off)
        cv2.line(img, (round(p0[0]), round(p0[1])), (round(p1[0]), round(p1[1])), LEAF_GREY, 1)


def render(plan: SynthPlan, margin_m: float = 1.0) -> np.ndarray:
    ppm = plan.px_per_m
    leaf = plan.style == "leaf"
    pts = [p for w in plan.walls for p in w]
    w_m = max(p[0] for p in pts) - min(p[0] for p in pts) + 2 * margin_m
    h_m = max(p[1] for p in pts) - min(p[1] for p in pts) + 2 * margin_m
    img = np.full((int(round(h_m * ppm)), int(round(w_m * ppm)), 3), 255, np.uint8)
    t = plan.thickness_m * ppm
    P = lambda p: to_px(plan, p, margin_m)  # noqa: E731

    for a, b in plan.walls:
        cv2.fillConvexPoly(img, _rect(P(a), P(b), t / 2, t / 2), RED if leaf else (0, 0, 0))

    for a, b in [(d[0], d[1]) for d in plan.doors] + plan.windows:
        cv2.fillConvexPoly(img, _rect(P(a), P(b), t / 2 + 1, 0), (255, 255, 255))

    for a, b in plan.windows:
        pa, pb = P(a), P(b)
        if leaf:
            _band_window(img, pa, pb, t)
            continue
        L = math.dist(pa, pb)
        u = ((pb[0] - pa[0]) / L, (pb[1] - pa[1]) / L)
        n = (-u[1], u[0])
        for off in (-t / 2 + 1, 0.0, t / 2 - 1):
            p0 = (pa[0] + n[0] * off, pa[1] + n[1] * off)
            p1 = (pb[0] + n[0] * off, pb[1] + n[1] * off)
            cv2.line(img, (round(p0[0]), round(p0[1])), (round(p1[0]), round(p1[1])), (0, 0, 0), 1)

    for a, b, kind in plan.doors:
        pa, pb = P(a), P(b)
        L = math.dist(pa, pb)
        u = ((pb[0] - pa[0]) / L, (pb[1] - pa[1]) / L)
        n = (-u[1], u[0])
        if leaf:
            _leaf_door(img, pa, L, u, n, ppm)
        elif kind == "single":
            _arc(img, pa, L, u, n)
        else:
            _arc(img, pa, L / 2, u, n)
            _arc(img, pb, L / 2, (-u[0], -u[1]), n)

    if plan.labels:
        pil = Image.fromarray(img)
        draw = ImageDraw.Draw(pil)
        font = ImageFont.truetype(FONT, max(8, int(0.25 * ppm)))
        for p, text in plan.labels:
            x, y = P(p)
            draw.text((x, y), text, fill=(0, 0, 0), font=font, anchor="mm")
        img = np.array(pil)
    return img


BOX_PLAN = SynthPlan(
    walls=[((0, 0), (6, 0)), ((6, 0), (6, 4)), ((6, 4), (0, 4)), ((0, 4), (0, 0)), ((3.5, 0), (3.5, 4))],
    doors=[((3.5, 1.0), (3.5, 1.9), "single"), ((0, 1.2), (0, 2.8), "double")],
    windows=[((1.0, 4.0), (2.2, 4.0))],
    labels=[((1.7, 2.0), "Stue"), ((4.7, 2.0), "Køkken"), ((1.7, 3.6), "3,35"), ((0.45, 3.3), "3,85"),
            ((1.7, 2.6), "H : 2,30")],
    px_per_m=100,
)
