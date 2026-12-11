"""Find the floor plans and address of a home on a Danish real estate listing page."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PlanImage:
    url: str
    caption: str | None = None  # e.g. "Stueplan", "1. sal", when the site gives one


class ListingError(Exception):
    """A problem with a listing link, worded for the user."""
