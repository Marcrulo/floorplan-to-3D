from dataclasses import replace

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from floorplan.pipeline import analyse
from synth import BOX_PLAN, FONT, render


def _two_floors(tmp_path):
    """BOX_PLAN twice side by side, titled above, the second with a higher ceiling."""
    upper = replace(BOX_PLAN, labels=[lb if not lb[1].startswith("H") else (lb[0], "H : 2,60") for lb in BOX_PLAN.labels])
    a, b = render(BOX_PLAN), render(upper)
    gap = np.full((a.shape[0], 200, 3), 255, np.uint8)
    img = np.vstack([np.full((120, 2 * a.shape[1] + 200, 3), 255, np.uint8), np.hstack([a, gap, b])])
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype(FONT, 30)
    draw.text((100, 150), "Stueplan", fill=(0, 0, 0), font=font, anchor="ls")
    draw.text((a.shape[1] + 300, 150), "1. sal", fill=(0, 0, 0), font=font, anchor="ls")
    path = tmp_path / "floors.png"
    cv2.imwrite(str(path), np.array(pil))
    return path


def test_floors_in_one_image_get_their_own_height_and_caption(tmp_path):
    plan, gray = analyse(str(_two_floors(tmp_path)))
    first = [w for w in plan.walls if w.id.startswith("f1-")]
    second = [w for w in plan.walls if w.id.startswith("f2-")]
    assert len(first) >= 4 and len(second) >= 4 and len(first) + len(second) == len(plan.walls)
    assert {w.height for w in first} == {2.3} and {w.height for w in second} == {2.6}
    assert all(w.wall_at_start is None or w.wall_at_start[:3] == w.id[:3] for w in plan.walls)
    assert all(o.wall_id[:3] == o.id[:3] for o in plan.openings)
    assert [lb.text for lb in plan.labels] == ["Stueplan", "1. sal"]
    assert plan.labels[0].position[0] < gray.shape[1] / 2 < plan.labels[1].position[0]
    assert sorted(r.name for r in plan.rooms) == ["Køkken", "Køkken", "Stue", "Stue"]
    assert max(x for w in first for x in (w.start[0], w.end[0])) < min(x for w in second for x in (w.start[0], w.end[0]))


def test_one_floor_has_no_prefix_or_caption(tmp_path):
    path = tmp_path / "p.png"
    cv2.imwrite(str(path), render(BOX_PLAN))
    plan, _ = analyse(str(path))
    assert plan.labels == [] and not any(w.id.startswith("f1-") for w in plan.walls)
