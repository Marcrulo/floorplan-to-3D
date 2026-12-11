"""Overlay of detection results on the source image, for checking a conversion by eye."""
from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from floorplan.model import Plan

COLOURS = {"door": (0, 160, 0), "double_door": (200, 0, 200), "window": (255, 128, 0)}  # BGR
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def draw_overlay(gray: np.ndarray, plan_px: Plan) -> np.ndarray:
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) // 2 + 127
    for r in plan_px.rooms:
        cv2.polylines(img, [np.round(np.array(r.polygon)).astype(np.int32)], True, (200, 160, 0), 1)
    for w in plan_px.walls:
        a, b = tuple(map(round, w.start)), tuple(map(round, w.end))
        cv2.line(img, a, b, (0, 0, 255), 2)
        cv2.circle(img, a, 3, (120, 0, 0), -1)
        cv2.circle(img, b, 3, (120, 0, 0), -1)
    for o in plan_px.openings:
        dx, dy = math.cos(o.angle) * o.width / 2, math.sin(o.angle) * o.width / 2
        a = (round(o.center[0] - dx), round(o.center[1] - dy))
        b = (round(o.center[0] + dx), round(o.center[1] + dy))
        cv2.line(img, a, b, COLOURS[o.kind], 6)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype(FONT, 18)
    except OSError:
        font = ImageFont.load_default()
    for r in plan_px.rooms:
        cx = sum(p[0] for p in r.polygon) / len(r.polygon)
        cy = sum(p[1] for p in r.polygon) / len(r.polygon)
        draw.text((cx, cy), r.name, fill=(0, 90, 200), font=font, anchor="mm")
    for lb in plan_px.labels:  # floor titles, when the image holds several floors
        draw.text(lb.position, lb.text, fill=(200, 0, 120), font=font, anchor="mm")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
