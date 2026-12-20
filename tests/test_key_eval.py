"""Room scoring against answer keys (tools/key_eval.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from key_eval import score_rooms  # noqa: E402

SQUARE = [[0, 0], [100, 0], [100, 100], [0, 100]]
RIGHT = [[100, 0], [200, 0], [200, 100], [100, 100]]


def test_room_found_when_its_outline_holds_the_point_and_named_when_the_name_matches():
    true = [{"name": "Stue", "at": [50, 50]}, {"name": "Køkken", "at": [150, 50]}]
    found = [{"name": "stue", "poly": SQUARE}, {"name": "Bad", "poly": RIGHT}]
    assert score_rooms(true, found) == {"rooms": [2, 0, 0], "named": 1}


def test_one_outline_holding_two_rooms_finds_only_one():
    true = [{"name": "Entré", "at": [50, 50]}, {"name": "Bad", "at": [150, 50]}]
    found = [{"name": "Entré/Bad", "poly": [[0, 0], [200, 0], [200, 100], [0, 100]]}]
    assert score_rooms(true, found) == {"rooms": [1, 1, 0], "named": 0}


def test_outline_holding_no_true_room_is_a_false_find():
    true = [{"name": "Stue", "at": [50, 50]}]
    found = [{"name": "Stue", "poly": SQUARE}, {"name": "", "poly": RIGHT}]
    assert score_rooms(true, found) == {"rooms": [1, 0, 1], "named": 1}
