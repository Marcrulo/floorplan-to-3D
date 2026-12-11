from dataclasses import replace

import cv2
import pytest

from floorplan.image import load_gray, wall_mask
from floorplan.ocr import parse_labels, read_words
from floorplan.scale import ScaleError, estimate_scale
from synth import BOX_PLAN, render, word_at


def test_scale_from_synthetic_labels_any_resolution():
    for ppm in (60, 100, 200):
        plan = replace(BOX_PLAN, px_per_m=ppm)
        mask, t = wall_mask(cv2.cvtColor(render(plan), cv2.COLOR_BGR2GRAY))
        s = estimate_scale(mask, [(3.35, word_at(plan, (1.7, 3.6), "3,35")), (3.85, word_at(plan, (0.45, 3.3), "3,85"))], t)
        assert abs(s - ppm) / ppm < 0.03, (ppm, s)


@pytest.mark.reference
def test_scale_reference_image():
    g = load_gray("tests/fixtures/edc_stueplan.png")
    mask, t = wall_mask(g)
    s = estimate_scale(mask, parse_labels(read_words(g, mask)).lengths, t)
    assert 127 <= s <= 135  # measured: 1023 px interior / 7.79 m = 131.3


def test_scale_error_when_no_agreement():
    mask, t = wall_mask(cv2.cvtColor(render(BOX_PLAN), cv2.COLOR_BGR2GRAY))
    with pytest.raises(ScaleError, match="--scale"):
        estimate_scale(mask, [], t)


def test_scale_ignores_spans_that_imply_impossible_wall_thickness():
    # Labels beside a window or door gap: the ray slips through and measures a far wall. Those spans
    # outnumber the good ones here, and their scales would make the 0.15 m walls only a few cm thick.
    mask, t = wall_mask(cv2.cvtColor(render(BOX_PLAN), cv2.COLOR_BGR2GRAY))
    good = [(3.35, word_at(BOX_PLAN, (1.7, 3.6), "3,35")), (3.85, word_at(BOX_PLAN, (0.45, 3.3), "3,85"))]
    bad = [(v, word_at(BOX_PLAN, (1.7, 3.6), "x")) for v in (0.80, 0.85, 0.90)]  # 3.35 m span read as < 1 m
    s = estimate_scale(mask, good + bad, t)
    assert abs(s - 100) / 100 < 0.03, s


def test_scale_takes_the_largest_agreeing_group_not_the_median():
    # Two labels agree on 100 px/m; two plausible but wrong spans (130, 140) put the median at 115, where
    # nothing agrees.
    mask, t = wall_mask(cv2.cvtColor(render(BOX_PLAN), cv2.COLOR_BGR2GRAY))
    good = [(3.35, word_at(BOX_PLAN, (1.7, 3.6), "3,35")), (3.85, word_at(BOX_PLAN, (0.45, 3.3), "3,85"))]
    span = 3.35 * 100  # what the first label's position measures
    bad = [(span / 130, word_at(BOX_PLAN, (1.7, 3.6), "x")), (span / 140, word_at(BOX_PLAN, (1.7, 3.6), "y"))]
    s = estimate_scale(mask, good + bad, t)
    assert abs(s - 100) / 100 < 0.03, s


def _room_mask(w_px, h_px):
    import numpy as np
    mask = np.zeros((h_px + 200, w_px + 200), bool)
    mask[80:100, 80:w_px + 120] = mask[h_px + 100:h_px + 120, 80:w_px + 120] = True
    mask[80:h_px + 120, 80:100] = mask[80:h_px + 120, w_px + 100:w_px + 120] = True
    return mask


def test_scale_from_room_size_pair_either_order():
    from floorplan.ocr import Word
    mask = _room_mask(400, 300)  # 4.00 m x 3.00 m inside at 100 px/m
    label = Word("4,00mx3,00m", (240, 240, 120, 20), 95)
    assert estimate_scale(mask, [], 20, [(4.00, 3.00, label)]) == pytest.approx(100, rel=0.01)
    assert estimate_scale(mask, [], 20, [(3.00, 4.00, label)]) == pytest.approx(100, rel=0.01)


def test_misread_room_size_pair_cannot_set_the_scale_alone():  # e.g. 11,38 read as 1,38: only its other side counts
    from floorplan.ocr import Word
    mask = _room_mask(400, 300)
    with pytest.raises(ScaleError):
        estimate_scale(mask, [], 20, [(1.38, 3.00, Word("138mx300m", (240, 240, 120, 20), 95))])
