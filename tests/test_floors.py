import numpy as np

from floorplan.floors import split_floors
from floorplan.ocr import Word

T = 19


def _box(mask, x0, y0, x1, y1):
    """A closed outline of walls T thick, outer edge on the given box."""
    mask[y0:y0 + T, x0:x1] = mask[y1 - T:y1, x0:x1] = True
    mask[y0:y1, x0:x0 + T] = mask[y0:y1, x1 - T:x1] = True


def _w(text, x, y, w=60):
    return Word(text, (x, y, w, 24), 95)


def test_side_by_side_titles_above():  # Mæglerhuset: "STUEPLAN" and "1.SAL" above-left of each floor
    m = np.zeros((600, 1200), bool)
    _box(m, 100, 150, 500, 450)
    _box(m, 700, 150, 1100, 450)
    floors = split_floors(m, [_w("STUEPLAN", 100, 110, 120), _w("1", 700, 110, 12), _w("sal", 718, 110, 40),
                              _w("Stue", 250, 290)], T)
    assert [f.title for f in floors] == ["STUEPLAN", "1. sal"]
    assert floors[0].box[0] == 0 and 500 <= floors[0].box[2] == floors[1].box[0] < 700
    assert floors[1].box[2] == 1200


def test_stacked_titles_below():  # home.dk: "1. Sal" sits between the floors, a little nearer the lower one
    m = np.zeros((700, 600), bool)
    _box(m, 100, 50, 500, 260)
    _box(m, 100, 340, 500, 550)
    floors = split_floors(m, [_w("1", 100, 290, 12), _w("Sal", 118, 290, 40), _w("Stue", 100, 588)], T)
    assert [f.title for f in floors] == ["1. Sal", "Stue"]
    assert 260 <= floors[0].box[3] == floors[1].box[1] < 340


def test_detached_shed_stays_with_its_floor():  # Mæglerhuset's Skur, left of the house, under the title
    m = np.zeros((600, 1200), bool)
    _box(m, 20, 150, 90, 260)
    _box(m, 160, 200, 500, 450)
    _box(m, 700, 200, 1100, 450)
    floors = split_floors(m, [_w("Stueplan", 20, 110, 120), _w("1.SAL", 700, 160)], T)
    assert [f.title for f in floors] == ["Stueplan", "1.SAL"]
    assert floors[0].box[2] >= 500


def test_one_title_is_one_floor():
    m = np.zeros((600, 1200), bool)
    _box(m, 100, 150, 500, 450)
    _box(m, 700, 150, 1100, 450)
    floors = split_floors(m, [_w("Stueplan", 100, 110, 120), _w("Køkken", 250, 290)], T)
    assert len(floors) == 1 and floors[0].title is None and floors[0].box == (0, 0, 1200, 600)


def test_titles_on_one_floor_are_one_floor():  # nothing to cut between them
    m = np.zeros((600, 1200), bool)
    _box(m, 100, 150, 1100, 450)
    floors = split_floors(m, [_w("Stueplan", 100, 110, 120), _w("Kælder", 600, 110, 80)], T)
    assert len(floors) == 1 and floors[0].title is None


def test_number_missed_by_ocr_is_read_again():  # EDC: the page-wide OCR read "1. sal" as just "sal"
    from PIL import Image, ImageDraw, ImageFont
    from synth import FONT
    m = np.zeros((600, 1200), bool)
    _box(m, 100, 150, 500, 450)
    _box(m, 700, 150, 1100, 450)
    pil = Image.new("L", (1200, 600), 255)
    ImageDraw.Draw(pil).text((700, 134), "1. sal", fill=0, font=ImageFont.truetype(FONT, 30), anchor="ls")
    gray = np.array(pil)
    x =700 + ImageFont.truetype(FONT, 30).getlength("1. ")
    floors = split_floors(m, [_w("Stueplan", 100, 110, 120), _w("sal", int(x), 110, 45)], T, gray)
    assert [f.title for f in floors] == ["Stueplan", "1. sal"]
    assert split_floors(m, [_w("Stueplan", 100, 110, 120), _w("sal", int(x), 110, 45)], T)[0].title is None
