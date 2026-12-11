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
        mask, _ = wall_mask(cv2.cvtColor(render(plan), cv2.COLOR_BGR2GRAY))
        s = estimate_scale(mask, [(3.35, word_at(plan, (1.7, 3.6), "3,35")), (3.85, word_at(plan, (0.45, 3.3), "3,85"))])
        assert abs(s - ppm) / ppm < 0.03, (ppm, s)


@pytest.mark.reference
def test_scale_reference_image():
    g = load_gray("tests/fixtures/edc_stueplan.png")
    mask, _ = wall_mask(g)
    s = estimate_scale(mask, parse_labels(read_words(g, mask)).lengths)
    assert 127 <= s <= 135  # measured: 1023 px interior / 7.79 m = 131.3


def test_scale_error_when_no_agreement():
    mask, _ = wall_mask(cv2.cvtColor(render(BOX_PLAN), cv2.COLOR_BGR2GRAY))
    with pytest.raises(ScaleError, match="--scale"):
        estimate_scale(mask, [])
