"""Tests marked `reference` need a real listing floor plan at tests/fixtures/edc_stueplan.png.

That image belongs to the listing's owner and is not part of the repository; put your own
copy there to run them. Without it they are skipped.
"""
from pathlib import Path

import pytest

REFERENCE = Path(__file__).parent / "fixtures" / "edc_stueplan.png"


def pytest_configure(config):
    config.addinivalue_line("markers", "reference: needs the (not committed) reference floor plan image")


def pytest_collection_modifyitems(config, items):
    if REFERENCE.exists():
        return
    skip = pytest.mark.skip(reason=f"reference image not present: {REFERENCE}")
    for item in items:
        if "reference" in item.keywords:
            item.add_marker(skip)
