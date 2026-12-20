import pytest
import cv2

from floorplan.image import load_gray, wall_mask
from floorplan.ocr import Word, merge_readings, parse_labels, read_words
from synth import BOX_PLAN, render


def test_parse_labels_classifies():
    W = lambda t, x, y, c=95: Word(t, (x, y, 40, 20), c)  # noqa: E731
    lab = parse_labels([W("3,44", 100, 100), W("Køkken", 90, 130), W("H", 300, 300), W(":", 320, 300),
                        W("2,30", 340, 300), W("op", 500, 500), W("Sy", 10, 10, 50), W("7,79", 600, 600)])
    assert [v for v, _ in lab.lengths] == [3.44, 7.79]
    assert lab.height_m == 2.30
    assert [w.text for w in lab.names] == ["Køkken"]


def test_read_words_on_synthetic_plan():
    g = cv2.cvtColor(render(BOX_PLAN), cv2.COLOR_BGR2GRAY)
    texts = {w.text for w in read_words(g, wall_mask(g)[0])}
    assert {"Stue", "Køkken", "3,35", "3,85", "2,30"} <= texts


def test_pieces_of_a_word_read_again_are_dropped():
    # Thomas Nielsen: the raw pass reads "Bryggers"; the cleaned pass reads "B" and "ers" inside it, which made
    # the room "ers/Bryggers".
    raw = [Word("Bryggers", (1650, 1177, 92, 22), 96), Word("3,45", (1612, 1211, 43, 19), 88)]
    clean = [Word("B", (1650, 1176, 13, 18), 91), Word("ers", (1710, 1180, 33, 14), 92),
             Word("3,45", (1611, 1210, 44, 20), 95)]
    assert sorted((w.text, w.conf) for w in merge_readings(raw, clean)) == [("3,45", 95), ("Bryggers", 96)]
    assert [w.text for w in merge_readings(clean[:2], raw[:1])] == ["Bryggers"]
    # home.dk: a sure piece does not beat the whole measurement either
    whole, piece = Word("4,66m", (567, 739, 63, 17), 73), Word("4", (567, 739, 12, 17), 92)
    assert [w.text for w in merge_readings([whole], [piece])] == ["4,66m"]
    assert [w.text for w in merge_readings([piece], [whole])] == ["4,66m"]


@pytest.mark.reference
def test_read_words_reference_image():
    g = load_gray("tests/fixtures/edc_stueplan.png")
    texts = {w.text for w in read_words(g, wall_mask(g)[0])}
    assert {"3,44", "1,83", "1,58", "2,35", "2,15", "5,71", "3,49", "7,79", "2,30", "Køkken", "Bad", "Stue"} <= texts


def test_common_danish_room_names_kept():
    words = ["WC", "Bad/WC", "Køkken/alrum", "Bryggers", "Gæste-WC", "op", "Sy", "/", "H"]
    names = [w.text for w in parse_labels([Word(t, (200 * i, 0, 40, 20), 50 if t == "Sy" else 90)
                                           for i, t in enumerate(words)]).names]
    assert names == ["WC", "Bad/WC", "Køkken/alrum", "Bryggers", "Gæste-WC"]


def _w(t, x, y):
    return Word(t, (x, y, 40, 20), 95)


def test_metres_with_unit():  # RealMæglerne: 7,54m and H:2,57m
    lab = parse_labels([_w("7,54m", 100, 100), _w("H:2,57m", 300, 300)])
    assert [v for v, _ in lab.lengths] == [7.54] and lab.height_m == 2.57


def test_plain_centimetres():  # home, Nybolig, EDC: 754 and H:300
    lab = parse_labels([_w("754", 100, 100), _w("H:300", 300, 300), _w("42", 500, 500), _w("5000", 600, 600)])
    assert [v for v, _ in lab.lengths] == [7.54] and lab.height_m == 3.0


def test_centimetres_with_unit_word():  # LokalBolig: 230 CM and Loftshøjde: 230 CM
    lab = parse_labels([_w("230", 100, 100), _w("CM", 145, 100),
                        _w("Loftshøjde", 300, 300), _w("230", 345, 300), _w("CM", 390, 300)])
    assert [v for v, _ in lab.lengths] == [2.30] and lab.height_m == 2.30
    assert "CM" not in [w.text for w in lab.names]


def test_metres_with_decimal_point():  # Mæglerhuset: "4.00 m" and "H: 2.70 m", the m read as its own word
    lab = parse_labels([_w("4.00", 100, 100), _w("m", 145, 100),
                        _w("H", 300, 300), _w("2.70", 345, 300), _w("m", 390, 300)])
    assert [v for v, _ in lab.lengths] == [4.00] and lab.height_m == 2.70
    assert lab.names == []


def test_metres_whose_point_ocr_dropped():  # Mæglerhuset's "3.23 m" is often read as "323m"
    lab = parse_labels([_w("323m", 100, 100), _w("1001m", 300, 300), _w("H", 500, 500), _w("243m", 545, 500)])
    assert [v for v, _ in lab.lengths] == [3.23, 10.01] and lab.height_m == 2.43


def test_grey_label_strokes_are_kept_as_text():  # Marcus Bolig: tiny labels blur to grey ~100-190 when scaled up
    import numpy as np
    from floorplan.ocr import _text_only
    gray = np.full((60, 200), 255, np.uint8)
    cv2.putText(gray, "444", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 180, 2)
    clean = _text_only(gray, np.zeros(gray.shape, bool))
    assert np.count_nonzero(clean == 0) >= 0.8 * np.count_nonzero(gray == 180)


def test_room_size_pairs():  # home.dk writes each room's size once, in its middle: "3,91 m x 4,09 m"
    W = lambda t, x, w=60: Word(t, (x, 100, w, 20), 95)  # noqa: E731
    cases = [
        ([W("3,91m", 100), W("x", 171, 8), W("4,09m", 189)], (3.91, 4.09)),
        ([W("323mx410m", 100, 150)], (3.23, 4.10)),  # one word, commas lost
        ([W("6,20mx", 100, 70), W("2,34m", 180)], (6.20, 2.34)),
        ([W("11,38", 100, 48), W("m", 156, 12), W("x", 180, 8), W("3,82", 199, 41), W("m", 249, 12)], (11.38, 3.82)),
        ([W("343mx305m", 100, 150), W("3,43", 100, 43)], (3.43, 3.05)),  # a second, overlapping reading
    ]
    for words, pair in cases:
        lab = parse_labels(words)
        assert [(a, b) for a, b, _ in lab.pairs] == [pair], words
        assert lab.lengths == [], words


def test_room_names_of_several_words_are_one_name():
    # EDC writes "Værelse med / lille køkken" on two lines; Thomas Nielsen "Teknik Rum" on one.
    W = lambda t, x, y, w, h=28: Word(t, (x, y, w, h), 96)  # noqa: E731
    lab = parse_labels([W("Værelse", 1104, 858, 135), W("med", 1252, 858, 67), W("lille", 1114, 899, 49),
                        W("køkken", 1177, 899, 113), W("Soveværelse", 1139, 483, 210),
                        W("Teknik", 472, 443, 36, 9), W("Rum", 512, 443, 25, 9), W("Stue", 686, 449, 72),
                        W("ned", 812, 1046, 56), W("OVN", 300, 1500, 40), W("OPV", 300, 1700, 40)])
    assert sorted(w.text for w in lab.names) == ["Soveværelse", "Stue", "Teknik Rum", "Værelse med lille køkken"]
    vm = next(w for w in lab.names if w.text.startswith("Værelse"))
    assert vm.box == (1104, 858, 1319 - 1104, 927 - 858)


def test_measurement_written_up_the_page_is_read():  # Mæglerhuset, Marcus Bolig: vertical labels were never read
    import numpy as np
    text = np.full((60, 220), 255, np.uint8)
    cv2.putText(text, "4,74", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
    gray = np.full((400, 300), 255, np.uint8)
    gray[90:310, 120:180] = cv2.rotate(text, cv2.ROTATE_90_COUNTERCLOCKWISE)  # reads bottom to top
    words = read_words(gray, np.zeros_like(gray, bool))
    labels = parse_labels(words)
    found = [(v, w) for v, w in labels.lengths if w.vertical]
    assert [v for v, _ in found] == [4.74]
    x, y = found[0][1].center
    assert 120 <= x <= 180 and 90 <= y <= 310  # turned back onto the page


def _name_over_height(height_text):
    import numpy as np
    from floorplan.ocr import Word
    gray = np.full((200, 300), 255, np.uint8)
    cv2.putText(gray, "Stue", (100, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    cv2.putText(gray, height_text, (95, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    return gray, [Word("Stue", (98, 55, 80, 60), 96)]  # OCR took both lines for one word (Gaarsdahl)


def test_height_under_a_room_name_is_read_again():
    from floorplan.ocr import height_under_names
    assert height_under_names(*_name_over_height("H:285")) == pytest.approx(2.85)


def test_implausible_height_under_a_name_is_ignored():
    from floorplan.ocr import height_under_names
    assert height_under_names(*_name_over_height("H:900")) is None
