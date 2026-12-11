"""Text recognition on floor plan images (Tesseract, Danish)."""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract

from floorplan.model import Pt


@dataclass
class Word:
    text: str
    box: tuple[int, int, int, int]  # x, y, w, h in original-image pixels
    conf: float

    @property
    def center(self) -> Pt:
        x, y, w, h = self.box
        return (x + w / 2, y + h / 2)


LENGTH_RE = re.compile(r"^\d{1,2},\d{2}$")
MIN_CONF = 30
NAME_MIN_CONF = 60
SHORT_NAMES = {"WC"}  # room names shorter than 3 letters; anything else that short is OCR noise


@dataclass
class Labels:
    lengths: list[tuple[float, Word]]
    height_m: float | None
    names: list[Word]


def _tesseract(img: np.ndarray, factor: float) -> list[Word]:
    d = pytesseract.image_to_data(img, lang="dan", config="--psm 11", output_type=pytesseract.Output.DICT)
    words = []
    for text, conf, x, y, w, h in zip(d["text"], d["conf"], d["left"], d["top"], d["width"], d["height"]):
        text = text.strip().rstrip(".:;")
        if not text or float(conf) < MIN_CONF:
            continue
        box = tuple(int(round(v / factor)) for v in (x, y, w, h))
        words.append(Word(text, box, float(conf)))
    return words


def _text_only(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Black-on-white image with walls, long lines and non-text-sized blobs removed."""
    ink = (gray < 160).astype(np.uint8)
    walls = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    hl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 60), np.uint8))
    vl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((60, 1), np.uint8))
    clean = ink & ~(walls | hl | vl) & 1
    n, lab, st, _ = cv2.connectedComponentsWithStats(clean)
    keep = np.zeros(n, bool)
    w, h = st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]
    # Glyphs are 8-45 px tall and never much wider than tall; small symbols (taps, arrows) often are.
    keep[1:] = (h >= 8) & (h <= 45) & (w <= 45) & (w <= 2 * h)
    return np.where(keep[lab], 0, 255).astype(np.uint8)


def _iou(a: Word, b: Word) -> float:
    ax, ay, aw, ah = a.box
    bx, by, bw, bh = b.box
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def read_words(gray: np.ndarray, mask: np.ndarray) -> list[Word]:
    """OCR twice (raw image, and a cleaned 2x upscale) and merge, keeping the more confident reading."""
    raw = _tesseract(gray, 1.0)
    clean = cv2.resize(_text_only(gray, mask), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    merged = list(raw)
    for w in _tesseract(clean, 2.0):
        clash = [m for m in merged if _iou(m, w) > 0.3]
        if all(w.conf > m.conf for m in clash):
            merged = [m for m in merged if m not in clash] + [w]
    return merged


def _is_punct(text: str) -> bool:
    return all(not c.isalnum() for c in text)


def _is_room_name(text: str) -> bool:
    """Words like "Stue", "WC", "Bad/WC", "Køkken/alrum", "Gæste-WC"; not stair marks like "op"."""
    parts = re.split(r"[/-]", text)
    return all(p.isalpha() and (len(p) >= 3 or p.upper() in SHORT_NAMES) for p in parts)


def parse_labels(words: list[Word]) -> Labels:
    lengths: list[tuple[float, Word]] = []
    height: float | None = None
    for w in words:
        if not LENGTH_RE.match(w.text):
            continue
        x, y, bw, bh = w.box
        left = [o for o in words if o is not w and not _is_punct(o.text)
                and abs(o.center[1] - w.center[1]) < bh and o.box[0] + o.box[2] <= x + 2 and x - (o.box[0] + o.box[2]) <= 3 * bh]
        nearest = max(left, key=lambda o: o.box[0] + o.box[2], default=None)
        if nearest is not None and nearest.text.rstrip(":").upper() == "H":
            height = float(w.text.replace(",", "."))
        else:
            lengths.append((float(w.text.replace(",", ".")), w))
    names = [w for w in words if _is_room_name(w.text) and w.conf >= NAME_MIN_CONF]
    return Labels(lengths, height, names)
