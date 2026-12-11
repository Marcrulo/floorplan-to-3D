from dataclasses import replace

import cv2
import numpy as np

from floorplan.image import load_gray, wall_mask
from synth import BOX_PLAN, render, to_px


def test_mask_thickness_tracks_resolution():
    for ppm in (60, 100, 200):
        img = render(replace(BOX_PLAN, px_per_m=ppm))
        mask, t = wall_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        assert abs(t - 0.15 * ppm) <= max(2, 0.1 * 0.15 * ppm), (ppm, t)


def test_mask_ignores_text_arcs_and_window_lines():
    img = render(BOX_PLAN)
    mask, _ = wall_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    x, y = map(int, to_px(BOX_PLAN, (1.7, 2.0)))  # "Stue" label
    assert not mask[y - 15:y + 15, x - 30:x + 30].any()
    x, y = map(int, to_px(BOX_PLAN, (1.6, 4.0)))  # window centre
    assert not mask[y - 3:y + 3, x - 3:x + 3].any()


def test_mask_ignores_coloured_fill_grey_blob_and_jpeg(tmp_path):
    img = render(BOX_PLAN)
    x0, y0 = map(int, to_px(BOX_PLAN, (4.0, 0.3)))
    x1, y1 = map(int, to_px(BOX_PLAN, (5.5, 1.5)))
    img[y0:y1, x0:x1] = (255, 209, 181)  # bathroom blue (BGR)
    img[y0 + 10:y0 + 50, x0 + 10:x0 + 60] = (128, 128, 128)  # stove grey
    p = tmp_path / "p.jpg"
    cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    mask, _ = wall_mask(load_gray(str(p)))
    assert not mask[y0 + 5:y1 - 5, x0 + 5:x1 - 5].any()


def test_transparent_png_background_is_white(tmp_path):
    img = render(BOX_PLAN)
    rgba = np.zeros((*img.shape[:2], 4), np.uint8)
    dark = img.min(axis=2) < 128
    rgba[dark, 3] = 255  # only the drawing is opaque, the rest is (0,0,0,0)
    p = tmp_path / "t.png"
    cv2.imwrite(str(p), rgba)
    g = load_gray(str(p))
    assert g[2, 2] == 255
    mask, t = wall_mask(g)
    assert mask.mean() < 0.2


def test_thinner_diagonal_interior_wall_kept():
    img = render(replace(BOX_PLAN, doors=[], windows=[], labels=[]))
    a = tuple(map(int, to_px(BOX_PLAN, (3.5, 2.5))))
    b = tuple(map(int, to_px(BOX_PLAN, (6.0, 3.6))))
    cv2.line(img, a, b, (0, 0, 0), 10)  # 0.10 m interior wall at ~24 degrees, outer walls are 0.15 m
    mask, t = wall_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    mid = tuple(map(int, to_px(BOX_PLAN, (4.75, 3.05))))
    assert mask[mid[1], mid[0]]


def test_short_wall_piece_between_openings_kept():
    plan = replace(BOX_PLAN, doors=[], labels=[], windows=[((0, 0.5), (0, 1.5)), ((0, 2.4), (0, 3.5))])
    mask, t = wall_mask(cv2.cvtColor(render(plan), cv2.COLOR_BGR2GRAY))
    x, y = map(int, to_px(plan, (0, 1.95)))  # 0.9 m wall stub between the two windows
    assert mask[y, x]


def test_small_dark_blobs_dropped():
    img = render(replace(BOX_PLAN, doors=[], windows=[], labels=[]))
    x, y = map(int, to_px(BOX_PLAN, (2.0, 2.0)))
    cv2.circle(img, (x, y), 10, (0, 0, 0), -1)  # stove burner / stair arrow sized blob
    mask, _ = wall_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    assert not mask[y - 12:y + 12, x - 12:x + 12].any()


def test_dark_grey_appliance_touching_wall_dropped():
    img = render(replace(BOX_PLAN, doors=[], windows=[], labels=[]))
    x0, y0 = map(int, to_px(BOX_PLAN, (1.0, 0.075)))
    img[y0:y0 + 60, x0:x0 + 60] = (80, 80, 80)  # dark-grey stove against the top wall
    for cx, cy, r in ((x0 + 18, y0 + 18, 12), (x0 + 42, y0 + 42, 10)):
        cv2.circle(img, (cx, cy), r, (0, 0, 0), 2)  # burner rings
    mask, _ = wall_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    assert not mask[y0 + 5:y0 + 60, x0:x0 + 60].any()


def test_red_walls_found_like_black_ones(tmp_path):
    img = render(BOX_PLAN)
    black_mask, black_t = wall_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    red = img.copy()
    red[img.max(axis=2) < 50] = (0, 0, 255)  # the drawing in pure red (BGR), as some agents' plans are
    p = tmp_path / "red.png"
    cv2.imwrite(str(p), red)
    mask, t = wall_mask(load_gray(str(p)))
    assert abs(t - black_t) <= 1
    assert (mask == black_mask).mean() > 0.99


def test_coloured_accent_on_black_plan_is_not_a_wall(tmp_path):
    img = render(replace(BOX_PLAN, labels=[]))
    a = tuple(map(int, to_px(BOX_PLAN, (6.6, 1.0))))
    b = tuple(map(int, to_px(BOX_PLAN, (6.6, 2.5))))
    cv2.line(img, a, b, (20, 160, 245), 15)  # orange entrance marker outside the plan, wall-sized
    p = tmp_path / "accent.png"
    cv2.imwrite(str(p), img)
    mask, _ = wall_mask(load_gray(str(p)))
    x, y = map(int, to_px(BOX_PLAN, (6.6, 1.75)))
    assert not mask[y, x]
