"""Text recognition on floor plan images (Tesseract, Danish)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
import pytesseract

from floorplan.model import Pt


@dataclass
class Word:
    text: str
    box: tuple[int, int, int, int]  # x, y, w, h in original-image pixels
    conf: float
    vertical: bool = False  # read from a turned copy: text running up or down the page

    @property
    def center(self) -> Pt:
        x, y, w, h = self.box
        return (x + w / 2, y + h / 2)


# Measurement styles: 7,79, 7,54m and 4.00 (with "m" as its own word) are metres; 754 (and "230 CM") are
# centimetres. "323m" is 3.23 m whose point OCR dropped: no room is hundreds of metres long.
METRES_RE = re.compile(r"^(\d{1,2}[,.]\d{2})m?$", re.IGNORECASE)
POINTLESS_RE = re.compile(r"^(\d{1,2})(\d{2})m$", re.IGNORECASE)
CM_RE = re.compile(r"^\d{2,4}$")
CM_RANGE = (50, 3000)
H_INLINE_RE = re.compile(r"^H:(.+)$", re.IGNORECASE)  # "H:300", "H:2,57m"
HEIGHT_M = (2.0, 4.0)  # a plausible room height
HEIGHT_MARK_REACH = 3  # letter heights left of a measurement where a lost "H:" is looked for
HEIGHT_WORDS = {"H", "LOFTSHØJDE"}  # a value right of one of these is the room height
MIN_CONF = 30
LANG = "dan"  # Tesseract language(s), e.g. "eng" or "dan+eng"
TEXT_INK = 200
NAME_MIN_CONF = 60
SHORT_NAMES = {"WC"}  # room names shorter than 3 letters; anything else that short is OCR noise
CONTAINED = 0.6  # a word this much inside another reading is a piece of it
NOT_NAMES = {"NED", "OPV", "OVN"}  # stair marks ("op" is too short already), appliances
PHRASE_GAP = 1.0  # words of one name: at most this many letter heights apart on a line
LINE_GAP = 0.6  # ... or on the next line, at most this many letter heights below


# A room's size written once in its middle (home.dk): "3,23 m x 4,10 m", often read as "323mx410m" or split
# over several words. The point may be lost; the last two digits are always the centimetres.
PAIR_RE = re.compile(r"^(\d{1,2}[,.]?\d{2})m?[x×]+(\d{1,2}[,.]?\d{2})m?$", re.IGNORECASE)


@dataclass
class Labels:
    lengths: list[tuple[float, Word]]
    height_m: float | None
    names: list[Word]
    pairs: list[tuple[float, float, Word]] = field(default_factory=list)  # (first, second, the label)


def _tesseract(img: np.ndarray, factor: float) -> list[Word]:
    d = pytesseract.image_to_data(img, lang=LANG, config="--psm 11", output_type=pytesseract.Output.DICT)
    words = []
    for text, conf, x, y, w, h in zip(d["text"], d["conf"], d["left"], d["top"], d["width"], d["height"]):
        text = text.strip().rstrip(".:;")
        if not text or float(conf) < MIN_CONF:
            continue
        box = tuple(int(round(v / factor)) for v in (x, y, w, h))
        words.append(Word(text, box, float(conf)))
    return words


def read_line(gray: np.ndarray, box: tuple[int, int, int, int]) -> str:
    """OCR one line of text in box (x0, y0, x1, y1), with a little white space around it."""
    x0, y0, x1, y1 = box
    pad = (y1 - y0) // 2
    crop = gray[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    return pytesseract.image_to_string(crop, lang=LANG, config="--psm 7").strip() if crop.size else ""


def _text_only(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Black-on-white image with walls, long lines and non-text-sized blobs removed."""
    # Small labels in a JPEG are grey and blurred (~100-190); a darker cut breaks their digits apart.
    ink = (gray < TEXT_INK).astype(np.uint8)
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


def _overlap_ratios(a: Word, b: Word) -> tuple[float, float, float]:
    """(intersection over union, share of a inside b, share of b inside a)."""
    ax, ay, aw, ah = a.box
    bx, by, bw, bh = b.box
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return (inter / union if union else 0.0, inter / (aw * ah) if aw * ah else 0.0,
            inter / (bw * bh) if bw * bh else 0.0)


def _beats(w: Word, m: Word) -> bool | None:
    """Whether reading w should replace reading m of the same text, or None if they read different text. Where
    one lies inside the other, it is a piece of a word the other read whole (Thomas Nielsen's "ers" inside
    "Bryggers", home.dk's "4" inside "4,66m"): the whole word wins if it is fairly sure, however sure the piece."""
    iou, w_in_m, m_in_w = _overlap_ratios(w, m)
    if m_in_w >= CONTAINED and w_in_m < CONTAINED and w.conf >= NAME_MIN_CONF:
        return True
    if w_in_m >= CONTAINED and m_in_w < CONTAINED and m.conf >= NAME_MIN_CONF:
        return False
    if iou > 0.3 or max(w_in_m, m_in_w) >= CONTAINED:
        return w.conf > m.conf
    return None


def merge_readings(raw: list[Word], clean: list[Word]) -> list[Word]:
    """Two OCR passes in one, keeping the better reading where they read the same text."""
    merged = list(raw)
    for w in clean:
        verdicts = [(m, _beats(w, m)) for m in merged]
        clash = [m for m, v in verdicts if v is not None]
        if all(v for _, v in verdicts if v is not None):
            merged = [m for m in merged if all(m is not c for c in clash)] + [w]
    return merged


def _is_measure(text: str) -> bool:
    return _metres(text) is not None or bool(PAIR_RE.match(text))


def _turned_back(w: Word, turn: int, shape: tuple[int, int]) -> Word:
    """A word read in a copy turned a quarter (cv2.ROTATE_90_*), with its box in the upright image."""
    H, W = shape
    x, y, bw, bh = w.box
    if turn == cv2.ROTATE_90_CLOCKWISE:  # upright (X, Y) is at turned (H - Y, X)
        box = (y, H - x - bw, bh, bw)
    else:  # counter-clockwise: upright (X, Y) is at turned (Y, W - X)
        box = (W - y - bh, x, bh, bw)
    return Word(w.text, box, w.conf, vertical=True)


def _vertical_words(images: list[tuple[np.ndarray, float]]) -> list[Word]:
    """Measurements written up or down the page, from both quarter turns of each (image, factor). A room size
    "A m x B m" is joined while still upright in the turned copy. Upside-down digits can read as another
    number ("288" for "882"); where readings overlap, the surer one wins."""
    found: list[Word] = []
    for img, factor in images:
        for turn in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            turned = _tesseract(cv2.rotate(img, turn), 1.0)
            pairs = [Word(f"{a:.2f}x{b:.2f}", w.box, w.conf) for a, b, w in _pairs(turned)]
            turned = [w for w in turned if not any(_overlap(w, p) for p in pairs)] + pairs
            found += [_scaled(_turned_back(w, turn, img.shape), factor) for w in turned if _is_measure(w.text)]
    kept: list[Word] = []
    for w in sorted(found, key=lambda w: -w.conf):
        if not any(_overlap_ratios(w, k)[0] > 0.3 for k in kept):
            kept.append(w)
    return kept


def _scaled(w: Word, factor: float) -> Word:
    return replace(w, box=tuple(int(round(v / factor)) for v in w.box))


def read_words(gray: np.ndarray, mask: np.ndarray) -> list[Word]:
    """OCR twice (raw image, and a cleaned 2x upscale) and merge, keeping the more confident reading; then
    measurements written vertically, from turned copies of the cleaned image."""
    clean = cv2.resize(_text_only(gray, mask), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    words = merge_readings(_tesseract(gray, 1.0), _tesseract(clean, 2.0))
    upright = [w for w in words if _is_measure(w.text)]
    vertical = [v for v in _vertical_words([(gray, 1.0), (clean, 2.0)])
                if not any(_overlap_ratios(v, u)[0] > 0.3 and u.conf >= v.conf for u in upright)]
    words = [w for w in words if not any(_overlap_ratios(w, v)[0] > 0.3 and v.conf > w.conf for v in vertical)]
    return [_with_height_mark(gray, mask, w, words) for w in words] + vertical


def _with_height_mark(gray: np.ndarray, mask: np.ndarray, w: Word, words: list[Word]) -> Word:
    """A measurement with unread ink just left of it may be a room height whose "H:" OCR lost, digits often
    misread with it (Mæglerhuset: "H: 2.76 m" read as "278m"). Read that line again from further left; only a
    height reading replaces the word."""
    if _metres(w.text) is None:
        return w
    x, y, bw, bh = w.box
    x0 = max(0, x - HEIGHT_MARK_REACH * bh)
    if any(o is not w and o.box[0] < x and o.box[0] + o.box[2] > x0 and abs(o.center[1] - w.center[1]) < bh
           for o in words):
        return w  # whatever is there was read already
    region = (gray[y:y + bh, x0:x] < TEXT_INK) & ~mask[y:y + bh, x0:x].astype(bool)
    if region.sum() < bh:  # blank, or only wall
        return w
    text = read_line(gray, (x0, y, x + bw, y + bh)).replace(" ", "")
    if (h := H_INLINE_RE.match(text)) and _metres(h.group(1)) is not None:
        return Word(text, (x0, y, x + bw - x0, bh), w.conf)
    return w


def _is_punct(text: str) -> bool:
    return all(not c.isalnum() for c in text)


def _is_room_name(text: str) -> bool:
    """Words like "Stue", "WC", "Bad/WC", "Køkken/alrum", "Gæste-WC"; not stair marks like "op"."""
    parts = re.split(r"[/-]", text)
    return all(p.isalpha() and (len(p) >= 3 or p.upper() in SHORT_NAMES) for p in parts)


def _metres(text: str) -> float | None:
    """The length a label states, in metres, or None if it isn't a measurement."""
    if m := METRES_RE.match(text):
        return float(m.group(1).replace(",", "."))
    if m := POINTLESS_RE.match(text):
        return float(f"{m.group(1)}.{m.group(2)}")
    if CM_RE.match(text) and CM_RANGE[0] <= int(text) <= CM_RANGE[1]:
        return int(text) / 100
    return None


def _pair_metres(s: str) -> float:
    digits = s.replace(",", "").replace(".", "")
    return float(f"{digits[:-2]}.{digits[-2:]}")


def _overlap(a: Word, b: Word) -> bool:
    ax, ay, aw, ah = a.box
    bx, by, bw, bh = b.box
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def _pairs(words: list[Word]) -> list[tuple[float, float, Word]]:
    """Room sizes "A m x B m", from one word or a run of words on one line (overlapping re-readings skipped)."""
    found: list[tuple[float, float, Word]] = []
    for w in words:
        x, y, bw, bh = w.box
        line = sorted((o for o in words if o is not w and abs(o.center[1] - w.center[1]) < bh / 2 and o.box[0] > x),
                      key=lambda o: o.box[0])
        run = [w]
        for o in [None] + line:
            if o is not None:
                end = run[-1].box[0] + run[-1].box[2]
                if o.box[0] < end - 2:
                    continue  # another reading of text already in the run
                if o.box[0] - end > 1.5 * bh:
                    break
                run.append(o)
            if m := PAIR_RE.match("".join(r.text for r in run)):
                x1 = max(r.box[0] + r.box[2] for r in run)
                y0, y1 = min(r.box[1] for r in run), max(r.box[1] + r.box[3] for r in run)
                label = Word(" ".join(r.text for r in run), (x, y0, x1 - x, y1 - y0), min(r.conf for r in run),
                             all(r.vertical for r in run))
                a, b = _pair_metres(m.group(1)), _pair_metres(m.group(2))
                if not any((a, b) == (fa, fb) and _overlap(label, fw) for fa, fb, fw in found):
                    found.append((a, b, label))
                break
    return found


def parse_labels(words: list[Word]) -> Labels:
    pairs = _pairs(words)
    words = [w for w in words if not any(_overlap(w, p) for _, _, p in pairs)]
    lengths: list[tuple[float, Word]] = []
    height: float | None = None
    for w in words:
        if (h := H_INLINE_RE.match(w.text)) and (v := _metres(h.group(1))) is not None:
            height = v
            continue
        value = _metres(w.text)
        if value is None:
            continue
        x, y, bw, bh = w.box
        left = [o for o in words if o is not w and not _is_punct(o.text)
                and abs(o.center[1] - w.center[1]) < bh and o.box[0] + o.box[2] <= x + 2 and x - (o.box[0] + o.box[2]) <= 3 * bh]
        nearest = max(left, key=lambda o: o.box[0] + o.box[2], default=None)
        if nearest is not None and nearest.text.rstrip(":").upper() in HEIGHT_WORDS:
            height = value
        else:
            lengths.append((value, w))
    names = [w for w in words if _is_room_name(w.text) and w.conf >= NAME_MIN_CONF
             and w.text.rstrip(":").upper() not in HEIGHT_WORDS | NOT_NAMES]
    return Labels(lengths, height, _phrases(names), pairs)


def _phrases(names: list[Word]) -> list[Word]:
    """Name words written together as one name ("Teknik Rum", EDC's "Værelse med" over "lille køkken"): side by
    side a word space apart, or on the next line right below, overlapping it. One Word each, read line by line."""
    def together(a: Word, b: Word) -> bool:
        (ax, ay, aw, ah), (bx, by, bw, bh) = a.box, b.box
        h = max(ah, bh)
        if abs(a.center[1] - b.center[1]) < h / 2:  # one line
            return max(bx - (ax + aw), ax - (bx + bw)) <= PHRASE_GAP * h
        gap = max(by - (ay + ah), ay - (by + bh))
        return 0 <= gap <= LINE_GAP * h and min(ax + aw, bx + bw) > max(ax, bx)

    uf = list(range(len(names)))

    def find(i: int) -> int:
        while uf[i] != i:
            uf[i] = uf[uf[i]]
            i = uf[i]
        return i

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if together(names[i], names[j]):
                uf[find(i)] = find(j)
    groups: dict[int, list[Word]] = {}
    for i, w in enumerate(names):
        groups.setdefault(find(i), []).append(w)
    out = []
    for g in groups.values():
        if len(g) == 1:
            out.append(g[0])
            continue
        lines: list[list[Word]] = []
        for w in sorted(g, key=lambda w: w.center[1]):
            if lines and abs(lines[-1][0].center[1] - w.center[1]) < max(lines[-1][0].box[3], w.box[3]) / 2:
                lines[-1].append(w)
            else:
                lines.append([w])
        text = " ".join(w.text for line in lines for w in sorted(line, key=lambda w: w.box[0]))
        x0, y0 = min(w.box[0] for w in g), min(w.box[1] for w in g)
        x1, y1 = max(w.box[0] + w.box[2] for w in g), max(w.box[1] + w.box[3] for w in g)
        out.append(Word(text, (x0, y0, x1 - x0, y1 - y0), min(w.conf for w in g)))
    return out


def height_under_names(gray: np.ndarray, names: list[Word]) -> float | None:
    """The room height written under a room's name ("Stue" / "H:285"), for when no height was read: OCR can
    take both lines for one word (Gaarsdahl), so read each name's block again as a block, twice the size."""
    for w in names:
        x, y, bw, bh = w.box
        crop = gray[max(0, y - 4):y + 2 * bh + 4, max(0, x - bh):x + bw + bh]
        if not crop.size:
            continue
        big = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        for line in pytesseract.image_to_string(big, lang=LANG, config="--psm 6").splitlines():
            if (h := H_INLINE_RE.match(line.replace(" ", ""))) and (v := _metres(h.group(1))) is not None \
                    and HEIGHT_M[0] <= v <= HEIGHT_M[1]:
                return v
    return None
