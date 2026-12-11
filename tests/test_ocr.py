import pytest
import cv2

from floorplan.image import load_gray, wall_mask
from floorplan.ocr import Word, parse_labels, read_words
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


@pytest.mark.reference
def test_read_words_reference_image():
    g = load_gray("tests/fixtures/edc_stueplan.png")
    texts = {w.text for w in read_words(g, wall_mask(g)[0])}
    assert {"3,44", "1,83", "1,58", "2,35", "2,15", "5,71", "3,49", "7,79", "2,30", "Køkken", "Bad", "Stue"} <= texts


def test_common_danish_room_names_kept():
    W = lambda t, c=90: Word(t, (0, 0, 40, 20), c)  # noqa: E731
    names = [w.text for w in parse_labels([W("WC"), W("Bad/WC"), W("Køkken/alrum"), W("Bryggers"), W("Gæste-WC"),
                                           W("op"), W("Sy", 50), W("/"), W("H")]).names]
    assert names == ["WC", "Bad/WC", "Køkken/alrum", "Bryggers", "Gæste-WC"]
