"""Image loading and wall-pixel detection."""
from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.morphology import skeletonize

DARK = 50  # walls are solid black (0-12) or a strong colour; dark-grey appliance fills (~80) and pale fills are lighter


def load_gray(path: str) -> np.ndarray:
    """Load an image as uint8 grayscale, compositing any alpha channel onto white.

    Some agents draw the whole plan in a strong colour such as pure red, which as brightness is mid-grey (~76)
    and would not count as wall. When strongly coloured ink outnumbers black ink, each pixel's grey is its
    darkest colour channel instead, so that colour is as dark as black. On a black plan, coloured accents
    (an orange entrance arrow) and pale fills keep their brightness.
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if img.dtype != np.uint8:
        img = (img / (np.iinfo(img.dtype).max / 255)).astype(np.uint8)
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)).round().astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    darkest = img.min(axis=2)
    coloured_ink = np.count_nonzero((darkest < DARK) & (gray >= DARK))
    return darkest if coloured_ink > np.count_nonzero(gray < DARK) else gray


def _open(mask: np.ndarray, k: int) -> np.ndarray:
    # A disk is rotation invariant, so diagonal walls survive as well as axis-aligned ones.
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def wall_mask(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (bool mask of wall pixels, wall thickness in px)."""
    dark = (gray < DARK).astype(np.uint8)
    coarse = _open(dark, 5)
    skel = skeletonize(coarse.astype(bool))
    dist = cv2.distanceTransform(coarse, cv2.DIST_L2, 5)
    samples = dist[skel]
    samples = samples[samples >= 2]
    if samples.size == 0:
        raise ValueError("No walls found in the image")
    t = float(2 * np.median(samples) - 1)

    # Interior walls can be markedly thinner than the (dominant) outer walls, so keep
    # anything at least ~40 % of the typical thickness.
    mask = _open(dark, max(5, round(0.4 * t)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool)
    # Walls are elongated; burners, arrows and other blobs are compact.
    keep[1:] = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]) >= 3 * t
    return keep[lab], t


TARGET_WALL_PX = 19.0  # outer-wall thickness of the reference plan, where all pixel constants were tuned


def normalize_resolution(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Resample so outer walls are ~TARGET_WALL_PX thick. Returns (image, factor applied)."""
    dark = (gray < DARK).astype(np.uint8)
    coarse = _open(dark, 3)
    skel = skeletonize(coarse.astype(bool))
    d = cv2.distanceTransform(coarse, cv2.DIST_L2, 5)[skel]
    d = d[d >= 1.5]
    if d.size == 0:
        return gray, 1.0
    outer = float(np.percentile(2 * d - 1, 90))  # outer walls are the thickest strokes on the plan
    factor = TARGET_WALL_PX / outer
    if abs(factor - 1) <= 0.1:
        return gray, 1.0
    if factor < 1:
        # Averaging would fade 1-2 px lines (door arcs, window frames) towards white; spreading the dark
        # pixels over the area that becomes one output pixel keeps them as dark as in the original.
        k = math.ceil(1 / factor)
        gray = cv2.erode(gray, np.ones((k, k), np.uint8))
    interp = cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC
    return cv2.resize(gray, None, fx=factor, fy=factor, interpolation=interp), factor
