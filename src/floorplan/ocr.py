"""Text recognition on floor plan images (Tesseract, Danish)."""
from __future__ import annotations

from dataclasses import dataclass

from floorplan.model import Pt


@dataclass
class Word:
    text: str
    box: tuple[int, int, int, int]  # x, y, w, h in original-image pixels
    conf: float

    @property
    def center(self) -> Pt:
        x, y, w, h = self.box
        return (x + w / 2, y + h / 2)
