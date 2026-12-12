"""Answer keys for sample plans (tools/plan_labels.py): the converter's result as labels, and scoring."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from plan_labels import from_plan, score, summary  # noqa: E402

from floorplan.model import Label, Opening, Plan, Room, Wall  # noqa: E402


def _truth():
    return {"walls": [{"a": [0, 0], "b": [400, 0]}, {"a": [400, 0], "b": [400, 300]}],
            "openings": [{"kind": "door", "a": [100, 0], "b": [180, 0]},
                         {"kind": "window", "a": [400, 100], "b": [400, 220]}],
            "texts": [{"text": "Stue", "at": [200, 150]}]}


def test_from_plan_gives_original_image_pixels():
    plan = Plan([Wall("w1", (0, 0), (200, 0), 10)],
                [Opening("o1", "double_door", "w1", (100, 0), 80, 0.0)],
                [Room("Køkken", [(0, 0), (200, 0), (200, 100), (0, 100)])], 2.5, 100,
                labels=[Label("1. sal", (100, 150))])
    d = from_plan(plan, 2.0)
    assert d["walls"] == [{"a": [0, 0], "b": [400, 0]}]
    assert d["openings"] == [{"kind": "door", "a": [120, 0], "b": [280, 0]}]
    assert d["texts"] == [{"text": "Køkken", "at": [200, 100]}, {"text": "1. sal", "at": [200, 300]}]


def test_a_perfect_result_scores_full():
    s = score(_truth(), _truth(), tol=10)
    assert s == {"wall_recall": 1.0, "wall_precision": 1.0, "doors": [1, 0, 0], "windows": [1, 0, 0],
                 "texts": [1, 0, 0]}
    assert summary(s) == "walls 100% found, 100% right, doors 1/1, windows 1/1, texts 1/1"


def test_misses_false_finds_and_wrong_kinds():
    found = {"walls": [{"a": [5, 3], "b": [400, 3]}, {"a": [0, 200], "b": [100, 200]}],  # one wall found, one false
             "openings": [{"kind": "door", "a": [105, 0], "b": [190, 0]},                # the door, a bit off
                          {"kind": "door", "a": [400, 110], "b": [400, 210]}],           # the window, as a door
             "texts": [{"text": " stue ", "at": [50, 50]}, {"text": "Bad", "at": [0, 0]}]}
    s = score(_truth(), found, tol=10)
    assert s["wall_recall"] == pytest.approx(400 / 700, abs=0.02)
    assert s["wall_precision"] == pytest.approx(395 / 495, abs=0.02)
    assert s["doors"] == [1, 0, 1] and s["windows"] == [0, 1, 0] and s["texts"] == [1, 0, 1]


def test_an_opening_far_from_the_true_one_is_not_it():
    found = {**_truth(), "openings": [{"kind": "door", "a": [250, 0], "b": [330, 0]}]}
    assert score(_truth(), found, tol=10)["doors"] == [0, 1, 1]
    assert math.isclose(score(_truth(), {**found, "walls": []}, tol=10)["wall_recall"], 0)
