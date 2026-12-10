# Floor plan image → Sweet Home 3D Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A CLI `floorplan2sh3d plan.png -o plan.sh3d` that turns a Danish listing floor plan image into an editable Sweet Home 3D home (walls, doors, windows, named rooms, correct scale), plus a `plan.json` intermediate.

**Architecture:** A pipeline of small pure functions over NumPy images: wall mask → OCR → scale → wall vectorization → openings → rooms, all in pixel space; then one conversion to metres (`Plan`), then exporters. The `.sh3d` file is a ZIP holding `Home.xml` plus four bundled door/window OBJ models.

**Tech Stack:** Python 3.12, OpenCV 5 (system), NumPy, Pillow, scikit-image (skeletonize), pytesseract + Tesseract 5 (`dan`), pytest. Java 21 (system) only for the load-check test.

**Spec:** `docs/superpowers/specs/2026-12-10-floorplan-to-sh3d-design.md`

## Global Constraints

- Plan JSON and all `Plan` coordinates in **metres**; `.sh3d` coordinates in **centimetres**; y axis points down in both (same as image).
- Wall height: from `H : x,xx` label, else **2.50 m**, overridable with `--height`.
- If fewer than 2 scale candidates agree (within 5 % of the median), raise `ScaleError` telling the user to pass `--scale <px per metre>`. Never guess.
- Wall ends must be joined (`wallAtStart`/`wallAtEnd`) where two walls meet at a node.
- Opening widths accepted: **0.5–2.6 m**.
- Non-goals: URL fetching, multiple storeys, stairs, terrace, fixtures, door swing direction.
- Virtualenv: `python3 -m venv --system-site-packages .venv` (system site packages are required: OpenCV 5.0 is installed system-wide). All commands below assume `.venv/bin/` on PATH.
- Sweet Home 3D lib dir (for the Java check): `$(flatpak info --user --show-location com.sweethome3d.Sweethome3d)/files/lib/sweethome3d/lib`.

## Review Focus

1. **PNG with transparent background**: `cv2.imread` drops alpha and transparent pixels are often (0,0,0), so the whole background turns into "wall". Expect alpha to be composited onto white → test in Task 2.
2. **Different image resolution**: the same plan at half or double size must give the same metres. Kernel sizes must derive from detected wall thickness, not fixed pixel values → test in Task 2 and Task 4.
3. **No readable metre labels**: expect a clear `ScaleError` mentioning `--scale`, and `--scale` must bypass OCR scale → tests in Task 3 and Task 8.
4. **Danish characters in room names** (`Entré`, `Køkken`, `Æ/Ø/Å`): must survive OCR→JSON→XML as UTF-8, XML-escaped → test in Task 7.
5. **JPEG artifacts and coloured fills** (blue bathroom, orange entry arrow, dark-grey stove): must not become walls → test in Task 2.

## File Structure

```
pyproject.toml                     package metadata, deps, console script floorplan2sh3d
.gitignore                         .venv, __pycache__, *.sh3d outputs, debug PNGs
src/floorplan/__init__.py
src/floorplan/model.py             Wall, Opening, Room, Plan dataclasses + JSON + to_metres
src/floorplan/image.py             load_gray, wall_mask
src/floorplan/ocr.py               Word, read_words, parse_labels
src/floorplan/scale.py             ScaleError, estimate_scale
src/floorplan/walls.py             vectorize_walls
src/floorplan/openings.py          detect_openings
src/floorplan/rooms.py             detect_rooms
src/floorplan/export_sh3d.py       write_sh3d
src/floorplan/assets/              door.obj, frontDoor.obj, doubleFrenchWindow126x200.obj,
                                   window85x123.obj (+ .png icons), catalog.json, LICENSE.txt
src/floorplan/debug.py             draw_overlay
src/floorplan/cli.py               convert(), main()
tools/extract_sh3d_assets.py       one-off: copies the 4 models from SH3D's Furniture.jar
tools/Sh3dCheck.java               loads a .sh3d with SH3D's own reader, prints counts
tests/synth.py                     renders synthetic plans with known geometry
tests/fixtures/edc_stueplan.png    the reference image
tests/test_*.py                    one per module + test_golden.py
```

Pixel-space stages reuse the `model.py` dataclasses with `units="px"`; `Plan.to_metres()` produces the final metre plan.

---

### Task 1: Project scaffold, data model, reference fixture

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/floorplan/__init__.py`, `src/floorplan/model.py`, `tests/fixtures/edc_stueplan.png`
- Test: `tests/test_model.py`

**Interfaces:**
- Produces (`floorplan.model`):
  - `Pt = tuple[float, float]`
  - `@dataclass Wall(id: str, start: Pt, end: Pt, thickness: float, wall_at_start: str | None = None, wall_at_end: str | None = None)`
  - `@dataclass Opening(id: str, kind: Literal["door", "double_door", "window"], wall_id: str, center: Pt, width: float, angle: float, exterior: bool = False)`. `angle` is in radians, the direction of the wall it sits in, `atan2(dy, dx)` in image coordinates.
  - `@dataclass Room(name: str, polygon: list[Pt])`
  - `@dataclass Plan(walls: list[Wall], openings: list[Opening], rooms: list[Room], wall_height: float, scale_px_per_m: float, units: Literal["px", "m"] = "px", source_image: str = "")`
  - `Plan.to_metres() -> Plan`: divides all coordinates, thicknesses and widths by `scale_px_per_m`, translates so the min x/y over all wall endpoints is (0, 0), returns `units="m"`. `wall_height` is already metres and unchanged.
  - `Plan.to_json() -> str` and `Plan.from_json(s: str) -> Plan` (lossless round-trip, `ensure_ascii=False`).

- [ ] **Step 1: Scaffold.** `pyproject.toml` (setuptools, `src/` layout, deps `numpy`, `opencv-python` **not** listed (system cv2), `pillow`, `scikit-image`, `pytesseract`; extra `dev = ["pytest"]`; `[project.scripts] floorplan2sh3d = "floorplan.cli:main"`; package data `floorplan/assets/*`). Create the venv, `pip install -e '.[dev]'`. Copy `the downloaded listing image` to `tests/fixtures/edc_stueplan.png` (if gone, ask the user for the image again).

- [ ] **Step 2: Write the failing tests**

```python
def test_json_roundtrip_keeps_danish_names():
    p = Plan(walls=[Wall("w0", (0, 0), (100, 0), 20, None, "w1"), Wall("w1", (100, 0), (100, 50), 20, "w0")],
             openings=[Opening("o0", "door", "w0", (50, 0), 30, 0.0, True)],
             rooms=[Room("Køkken/Stue", [(0, 0), (100, 0), (100, 50)])],
             wall_height=2.3, scale_px_per_m=100.0)
    q = Plan.from_json(p.to_json())
    assert q == p
    assert "Køkken" in p.to_json()

def test_to_metres_scales_and_translates():
    p = Plan(walls=[Wall("w0", (200, 300), (400, 300), 20)], openings=[], rooms=[Room("A", [(200, 300), (400, 300), (400, 500)])],
             wall_height=2.5, scale_px_per_m=100.0)
    m = p.to_metres()
    assert m.units == "m"
    assert m.walls[0].start == (0.0, 0.0) and m.walls[0].end == (2.0, 0.0)
    assert m.walls[0].thickness == 0.2
    assert m.rooms[0].polygon[2] == (2.0, 2.0)
    assert m.wall_height == 2.5
```

- [ ] **Step 3: Run** `pytest tests/test_model.py -v` → FAIL (module missing).
- [ ] **Step 4: Implement `model.py`.** Tuples must come back as tuples from JSON (convert lists on load).
- [ ] **Step 5: Run** `pytest tests/test_model.py -v` → PASS.
- [ ] **Step 6: Commit** `git add -A && git commit -m "feat: project scaffold and plan data model"`

---

### Task 2: Image loading, wall mask, synthetic plan renderer

**Files:**
- Create: `src/floorplan/image.py`, `tests/synth.py`
- Test: `tests/test_image.py`

**Interfaces:**
- Produces (`floorplan.image`):
  - `load_gray(path: str) -> np.ndarray` (uint8 H×W). Reads with `cv2.IMREAD_UNCHANGED`; if 4 channels, composite onto white using alpha; then grayscale.
  - `wall_mask(gray: np.ndarray) -> tuple[np.ndarray, float]`. Returns (bool mask of wall pixels, wall thickness in px).
- Produces (`tests/synth.py`), used by all later tests:
  - `@dataclass SynthPlan(walls: list[tuple[Pt, Pt]], doors: list[tuple[Pt, Pt, str]], windows: list[tuple[Pt, Pt]], labels: list[tuple[Pt, str]], px_per_m: float, thickness_m: float = 0.15)`. Geometry is given **in metres**. `doors` entries are `(a, b, kind)`, kind `"single"` or `"double"`, and lie on a wall's centre line. `a` is the hinge.
  - `render(plan: SynthPlan, margin_m: float = 1.0) -> np.ndarray` (BGR uint8). White background, walls as black thick lines (`thickness_m * px_per_m`, square caps). Door/window spans are erased from walls. A single door gets a 1 px arc of radius |ab| centred at `a` over 90° on the +normal side plus a leaf line. A double door gets two arcs of radius |ab|/2 centred at `a` and `b`. A window gets 3 thin parallel lines inside the wall band. Labels use PIL with `/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf` at `0.25 * px_per_m` px, centred at the point.
  - `to_px(plan: SynthPlan, p: Pt, margin_m: float = 1.0) -> Pt`.
  - `BOX_PLAN`: a 6 × 4 m rectangle of 4 walls, an interior wall at x = 3.5 from y = 0 to y = 4 with a single door from (3.5, 1.0) to (3.5, 1.9), a window on the bottom wall from (1.0, 4.0) to (2.2, 4.0), a double door on the left wall from (0, 1.2) to (0, 2.8), labels `"Stue"` at (1.7, 2.0), `"Køkken"` at (4.7, 2.0), `"3,35"` at (1.7, 3.6), `"3,85"` at (0.45, 3.3), `"H : 2,30"` at (1.7, 2.6), px_per_m = 100. `walls` lists the 4 outer walls first, then the interior wall. The length labels are the true face-to-face interior spans: from (1.7, 3.6) the nearest wall is the bottom one, so it measures horizontally 0.075→3.425 = 3.35 m; from (0.45, 3.3) the nearest is the left wall, so it measures vertically 0.075→3.925 = 3.85 m.
  - `word_at(plan: SynthPlan, p: Pt, text: str) -> Word`: a 40×20 px `Word` (conf 95) centred at `to_px(plan, p)`. Tests in Tasks 4 and 7 use it. Import `Word` from `floorplan.ocr`; until Task 3 exists, define `word_at` in Task 3 instead.

- [ ] **Step 1: Write the failing tests**

```python
def test_mask_thickness_tracks_resolution():
    for ppm in (60, 100, 200):
        img = render(replace(BOX_PLAN, px_per_m=ppm))
        mask, t = wall_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        assert abs(t - 0.15 * ppm) <= max(2, 0.1 * 0.15 * ppm)

def test_mask_ignores_text_arcs_and_window_lines():
    img = render(BOX_PLAN)
    mask, _ = wall_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    x, y = map(int, to_px(BOX_PLAN, (1.7, 2.0)))           # "Stue" label
    assert not mask[y - 15:y + 15, x - 30:x + 30].any()
    x, y = map(int, to_px(BOX_PLAN, (1.6, 4.0)))           # window centre
    assert not mask[y - 3:y + 3, x - 3:x + 3].any()

def test_mask_ignores_coloured_fill_grey_blob_and_jpeg(tmp_path):
    img = render(BOX_PLAN)
    x0, y0 = map(int, to_px(BOX_PLAN, (4.0, 0.3))); x1, y1 = map(int, to_px(BOX_PLAN, (5.5, 1.5)))
    img[y0:y1, x0:x1] = (255, 209, 181)                     # bathroom blue (BGR)
    img[y0 + 10:y0 + 50, x0 + 10:x0 + 60] = (128, 128, 128) # stove grey
    p = tmp_path / "p.jpg"; cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    mask, _ = wall_mask(load_gray(str(p)))
    assert not mask[y0 + 5:y1 - 5, x0 + 5:x1 - 5].any()

def test_transparent_png_background_is_white(tmp_path):
    img = render(BOX_PLAN)
    rgba = np.zeros((*img.shape[:2], 4), np.uint8)
    dark = img.min(axis=2) < 128
    rgba[dark, 3] = 255                                     # only drawing is opaque, rest is (0,0,0,0)
    p = tmp_path / "t.png"; cv2.imwrite(str(p), rgba)
    g = load_gray(str(p))
    assert g[2, 2] == 255
    mask, t = wall_mask(g)
    assert mask.mean() < 0.2
```

- [ ] **Step 2: Run** `pytest tests/test_image.py -v` → FAIL.
- [ ] **Step 3: Implement `synth.py`, `load_gray`, `wall_mask`.** Algorithm for `wall_mask`:
  1. `dark = gray < 100` (the stove is 128–150 and the blue fill about 200, so neither counts).
  2. Open with a 5×5 square to remove strokes ≤ 4 px (text, arcs, window lines).
  3. Thickness `t` = median of `2 * distanceTransform` sampled on the skeleton (`skimage.morphology.skeletonize`) of the step-2 mask, only at skeleton pixels whose distance value is ≥ 2.
  4. Re-open the step-1 mask with a square kernel of `max(5, round(0.6 * t))`.
  5. Drop connected components with area < `(3t)²` (compass, arrows).
  6. Return `(mask, t)`.
- [ ] **Step 4: Run** `pytest tests/test_image.py -v` → PASS. Also check the reference image: `python -c "from floorplan.image import *; m,t=wall_mask(load_gray('tests/fixtures/edc_stueplan.png')); print(t)"` → about 20.
- [ ] **Step 5: Commit** `feat: wall mask and synthetic plan renderer`

---

### Task 3: OCR and label parsing

**Files:**
- Create: `src/floorplan/ocr.py`
- Test: `tests/test_ocr.py`

**Interfaces:**
- Consumes: `wall_mask` (Task 2) to blank walls before the second OCR pass.
- Produces (`floorplan.ocr`):
  - `@dataclass Word(text: str, box: tuple[int, int, int, int], conf: float)`, box = (x, y, w, h) in original-image px. `Word.center -> Pt`.
  - `read_words(gray: np.ndarray, mask: np.ndarray) -> list[Word]`
  - `@dataclass Labels(lengths: list[tuple[float, Word]], height_m: float | None, names: list[Word])`
  - `parse_labels(words: list[Word]) -> Labels`

- [ ] **Step 1: Write the failing tests**

```python
def test_parse_labels_classifies():
    W = lambda t, x, y, c=95: Word(t, (x, y, 40, 20), c)
    lab = parse_labels([W("3,44", 100, 100), W("Køkken", 90, 130), W("H", 300, 300), W(":", 320, 300),
                        W("2,30", 340, 300), W("op", 500, 500), W("Sy", 10, 10, 50), W("7,79", 600, 600)])
    assert [v for v, _ in lab.lengths] == [3.44, 7.79]
    assert lab.height_m == 2.30
    assert [w.text for w in lab.names] == ["Køkken"]

def test_read_words_on_synthetic_plan():
    g = cv2.cvtColor(render(BOX_PLAN), cv2.COLOR_BGR2GRAY)
    texts = {w.text for w in read_words(g, wall_mask(g)[0])}
    assert {"Stue", "Køkken", "3,35", "3,85", "2,30"} <= texts

def test_read_words_reference_image():
    g = load_gray("tests/fixtures/edc_stueplan.png")
    texts = {w.text for w in read_words(g, wall_mask(g)[0])}
    assert {"3,44", "1,83", "1,58", "2,35", "2,15", "5,71", "3,49", "7,79", "2,30", "Køkken", "Bad", "Stue"} <= texts
```

- [ ] **Step 2: Run** `pytest tests/test_ocr.py -v` → FAIL.
- [ ] **Step 3: Implement.**
  - `read_words` runs Tesseract twice with `-l dan --psm 11` (`pytesseract.image_to_data`, `Output.DICT`):
    - pass A on the raw gray;
    - pass B on a cleaned image upscaled 2×, with box coordinates divided by 2. Cleaned = dark pixels (`< 160`) minus the dilated wall mask, minus long lines (open with 1×60 and 60×1), keeping only components with 8 ≤ h ≤ 45 and w ≤ 45, rendered black on white.
  - Drop words with conf < 30 or empty text. Strip trailing punctuation `.:;`.
  - Merge the two passes: words whose boxes overlap (IoU > 0.3) keep the higher-confidence one. Measured on the reference: pass A misses `1,83`, `2,35`, `Entré`; pass B misreads `7,79` as `1,19` (conf 90 vs 92), and the merge fixes both.
  - `parse_labels`:
    - lengths: words matching `^\d{1,2},\d{2}$`;
    - height: a length word whose nearest word to the left on the same line (|Δy| < h, within 3 box heights) is `H` or `H:`, so it's excluded from lengths;
    - names: alphabetic (Danish letters allowed), length ≥ 3, conf ≥ 60.
- [ ] **Step 4: Run** `pytest tests/test_ocr.py -v` → PASS.
- [ ] **Step 5: Commit** `feat: OCR with two-pass merge and label parsing`

---

### Task 4: Scale estimation

**Files:**
- Create: `src/floorplan/scale.py`
- Test: `tests/test_scale.py`

**Interfaces:**
- Consumes: `Labels`, `Word` (Task 3), wall mask (Task 2).
- Produces: `class ScaleError(Exception)`; `estimate_scale(mask: np.ndarray, lengths: list[tuple[float, Word]]) -> float` (px per metre).

- [ ] **Step 1: Write the failing tests**

```python
def test_scale_from_synthetic_labels_any_resolution():
    for ppm in (60, 100, 200):
        plan = replace(BOX_PLAN, px_per_m=ppm)
        mask, _ = wall_mask(cv2.cvtColor(render(plan), cv2.COLOR_BGR2GRAY))
        s = estimate_scale(mask, [(3.35, word_at(plan, (1.7, 3.6), "3,35")), (3.85, word_at(plan, (0.45, 3.3), "3,85"))])
        assert abs(s - ppm) / ppm < 0.03

def test_scale_reference_image():
    g = load_gray("tests/fixtures/edc_stueplan.png"); mask, _ = wall_mask(g)
    s = estimate_scale(mask, parse_labels(read_words(g, mask)).lengths)
    assert 127 <= s <= 135          # measured: 1023 px interior / 7.79 m = 131.3

def test_scale_error_when_no_agreement():
    mask, _ = wall_mask(cv2.cvtColor(render(BOX_PLAN), cv2.COLOR_BGR2GRAY))
    with pytest.raises(ScaleError, match="--scale"):
        estimate_scale(mask, [])
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement `estimate_scale`.** For each `(value, word)`:
  - From the word centre, cast four axis-aligned rays through non-wall pixels until the first wall pixel. This gives distances dL, dR, dU, dD.
  - If min(dU, dD) ≤ min(dL, dR), the label sits next to a horizontal wall, so span = dL + dR; otherwise span = dU + dD.
  - Candidate = span / value. Skip rays that leave the image.
  - Take the median `m`, keep candidates within 5 % of `m`, and require ≥ 2 of them, else raise `ScaleError("Could not determine scale from the plan's labels; pass --scale <pixels per metre>")`. Return the mean of the kept candidates.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: scale estimation from metre labels`

---

### Task 5: Wall vectorization

**Files:**
- Create: `src/floorplan/walls.py`
- Test: `tests/test_walls.py`

**Interfaces:**
- Consumes: mask and thickness (Task 2); `Wall` (Task 1).
- Produces: `vectorize_walls(mask: np.ndarray, thickness: float) -> list[Wall]` (px units; ids `"w0"…`; `wall_at_start`/`wall_at_end` set wherever exactly two walls share a node; free ends extended by `thickness/2`).

- [ ] **Step 1: Write the failing tests**

```python
def _near(a, b, tol): return math.dist(a, b) <= tol

def test_box_walls_recovered():
    plan = replace(BOX_PLAN, doors=[], windows=[], labels=[])
    mask, t = wall_mask(cv2.cvtColor(render(plan), cv2.COLOR_BGR2GRAY))
    walls = vectorize_walls(mask, t)
    assert len(walls) == 7       # top and bottom split at the interior wall's T-junctions (4) + left + right + interior
    corners = [to_px(plan, c) for c in [(0, 0), (6, 0), (6, 4), (0, 4)]]
    ends = [w.start for w in walls] + [w.end for w in walls]
    for c in corners:
        assert any(_near(c, e, 3) for e in ends)
    for w in walls:            # axis-aligned exactly
        assert w.start[0] == w.end[0] or w.start[1] == w.end[1]
    corner_walls = [w for w in walls if any(_near(w.start, c, 3) or _near(w.end, c, 3) for c in corners)]
    assert all(w.wall_at_start or w.wall_at_end for w in corner_walls)

def test_diagonal_wall_kept():
    plan = SynthPlan(walls=[((0, 0), (4, 0)), ((4, 0), (4, 3)), ((4, 3), (0, 3)), ((0, 3), (0, 0)), ((0, 1.5), (2, 3))],
                     doors=[], windows=[], labels=[], px_per_m=100)
    mask, t = wall_mask(cv2.cvtColor(render(plan), cv2.COLOR_BGR2GRAY))
    diag = [w for w in vectorize_walls(mask, t) if w.start[0] != w.end[0] and w.start[1] != w.end[1]]
    assert len(diag) == 1
    a = math.degrees(math.atan2(diag[0].end[1] - diag[0].start[1], diag[0].end[0] - diag[0].start[0])) % 180
    assert abs(a - 36.87) < 3

def test_free_end_reaches_wall_face():
    plan = SynthPlan(walls=[((0, 0), (3, 0))], doors=[], windows=[], labels=[], px_per_m=100)
    mask, t = wall_mask(cv2.cvtColor(render(plan), cv2.COLOR_BGR2GRAY))
    (w,) = vectorize_walls(mask, t)
    xs = sorted([w.start[0], w.end[0]])
    assert abs(xs[0] - to_px(plan, (0, 0))[0] + 7.5) <= 3 and abs(xs[1] - to_px(plan, (3, 0))[0] - 7.5) <= 3
```

(The synth renderer uses square caps, so a drawn wall extends `thickness/2` past its endpoints; the face sits 7.5 px beyond the centre-line endpoint at 100 px/m.)

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
  1. Skeletonize the mask.
  2. Node pixels are skeleton pixels with 8-neighbour count ≠ 2. Group adjacent node pixels (connected components of node pixels dilated by 1) into nodes; each node's position is the centroid.
  3. Trace every edge from a node through degree-2 pixels to the next node.
  4. Prune spur edges ending in a degree-1 node with length < 1.5·t, and repeat until stable.
  5. Simplify each edge path with `cv2.approxPolyDP(eps = max(2, t/4))`. Each polyline segment becomes a wall, and interior polyline vertices become degree-2 nodes.
  6. Merge nodes closer than t (corner skeletons fork near corners).
  7. Merge consecutive collinear walls through a degree-2 node (direction difference < 3°).
  8. Snap: walls within 3° of horizontal get both nodes' y set to their mean; same for vertical/x. Nodes are shared, so neighbours follow.
  9. Extend degree-1 (free) ends by t/2 along the wall direction.
  10. Link `wall_at_start`/`wall_at_end` for nodes with exactly 2 incident walls.
  11. Thickness per wall = t.
- [ ] **Step 4: Run** → PASS. Also run on the reference image and print the count (expect about 15–25 walls, with one diagonal bathroom wall around 27°).
- [ ] **Step 5: Commit** `feat: wall vectorization from skeleton graph`

---

### Task 6: Openings (doors, double doors, windows)

**Files:**
- Create: `src/floorplan/openings.py`
- Test: `tests/test_openings.py`

**Interfaces:**
- Consumes: gray, mask, thickness, walls (px), scale (px/m).
- Produces: `detect_openings(gray: np.ndarray, mask: np.ndarray, walls: list[Wall], thickness: float, px_per_m: float) -> tuple[list[Wall], list[Opening]]`. Returns the wall list including new bridging walls (linked at both ends to the walls they bridge) and openings in px, each with `wall_id` = its bridging wall and `exterior` set.

- [ ] **Step 1: Write the failing tests**

```python
def _detect(plan):
    img = render(plan); g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); mask, t = wall_mask(g)
    walls = vectorize_walls(mask, t)
    return detect_openings(g, mask, walls, t, plan.px_per_m)

def test_box_plan_openings():
    walls, ops = _detect(BOX_PLAN)
    kinds = sorted(o.kind for o in ops)
    assert kinds == ["door", "double_door", "window"]
    by = {o.kind: o for o in ops}
    assert abs(by["window"].width / 100 - 1.2) < 0.1
    assert abs(by["double_door"].width / 100 - 1.6) < 0.1
    assert by["double_door"].exterior and not by["door"].exterior and by["window"].exterior
    ids = {w.id for w in walls}
    assert all(o.wall_id in ids for o in ops)

def test_open_passage_gets_no_opening():
    plan = replace(BOX_PLAN, doors=[], windows=[], labels=[],
                   walls=BOX_PLAN.walls[:4] + [((3.5, 0), (3.5, 1.0)), ((3.5, 1.9), (3.5, 4))])
    _, ops = _detect(plan)
    assert ops == []

def test_reference_openings():
    g = load_gray("tests/fixtures/edc_stueplan.png"); mask, t = wall_mask(g)
    walls = vectorize_walls(mask, t)
    _, ops = detect_openings(g, mask, walls, t, 131.3)
    kinds = sorted(o.kind for o in ops)
    assert kinds.count("window") == 2 and kinds.count("double_door") == 1 and kinds.count("door") == 3
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
  1. **Candidate gaps:** for every pair of free wall ends (degree-1 nodes: no `wall_at_*` on that side and no other wall end within t), with distance d in [0.5, 2.6]·px_per_m, require that:
     - the straight segment between them has < 10 % wall-mask pixels;
     - each end's outward wall direction points toward the other end within 35°. (The reference entré→stue door is about 29° off on one side.)
     
     Pair greedily by ascending d; each end is used once.
  2. **Thin-line mask:** `(gray < 160) & ~dilate(mask, t//2 + 2)`, then dilated by 2.
  3. **Classify** (u = gap direction, n = normal, L = gap length):
     - *single door*: for hinge h ∈ {a, b}, sample angles every 2° on the circle centre h radius L; door if the longest contiguous run of hits is ≥ 60°.
     - *double door*: circles radius L/2 at both a and b each have a run ≥ 60°.
     - *window*: in the band (gap segment ± t/2 along n, shrunk by 2 px along u), at least 2 distinct thin lines parallel to u. Test this by projecting thin pixels onto n and counting ≥ 2 peaks, each covering ≥ 60 % of L.
     - else: open passage, with no bridge and no opening.
     
     Test single door before double door.
  4. **Bridge wall** for door/window: `Wall(start=a, end=b, thickness=t)`, linked to the two walls whose ends it joins (update their `wall_at_*` too).
  5. **Exterior flag:** compute the free-space component touching the image border, on `~mask` with all bridges drawn in at thickness t. The opening is exterior if either point at gap centre ± n·(t + 0.3·px_per_m) lies in that component.
  6. Opening `center` = midpoint, `width` = L, `angle` = atan2 of u.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: detect doors, double doors and windows in wall gaps`

---

### Task 7: Rooms

**Files:**
- Create: `src/floorplan/rooms.py`
- Test: `tests/test_rooms.py`

**Interfaces:**
- Consumes: mask, walls incl. bridges (Task 6), `Labels.names` (Task 3), px_per_m.
- Produces: `detect_rooms(mask: np.ndarray, walls: list[Wall], names: list[Word], px_per_m: float) -> list[Room]` (px polygons).

- [ ] **Step 1: Write the failing tests**

```python
def test_box_rooms_named():
    g = cv2.cvtColor(render(BOX_PLAN), cv2.COLOR_BGR2GRAY); mask, t = wall_mask(g)
    walls, _ = detect_openings(g, mask, vectorize_walls(mask, t), t, 100)
    rooms = detect_rooms(mask, walls, [word_at(BOX_PLAN, (1.7, 2.0), "Stue"), word_at(BOX_PLAN, (4.7, 2.0), "Køkken")], 100)
    assert sorted(r.name for r in rooms) == ["Køkken", "Stue"]
    stue = next(r for r in rooms if r.name == "Stue")
    area = abs(cv2.contourArea(np.array(stue.polygon, np.float32))) / 100**2
    assert abs(area - 3.35 * 3.85) < 0.3

def test_open_plan_merges_names_and_unnamed_dropped():
    plan = replace(BOX_PLAN, walls=BOX_PLAN.walls[:4], doors=[], labels=[])
    g = cv2.cvtColor(render(plan), cv2.COLOR_BGR2GRAY); mask, t = wall_mask(g)
    walls, _ = detect_openings(g, mask, vectorize_walls(mask, t), t, 100)
    rooms = detect_rooms(mask, walls, [word_at(plan, (4.7, 1.0), "Køkken"), word_at(plan, (1.7, 3.0), "Stue")], 100)
    assert [r.name for r in rooms] == ["Køkken/Stue"]
    assert detect_rooms(mask, walls, [], 100) == []
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
  1. Free space = `~mask` with every wall from `walls` drawn in at its thickness (this closes door/window gaps; open passages stay open).
  2. Take connected components (4-connectivity). Drop the component touching the border and components < 1 m².
  3. For each component, collect the names whose box centre lies in it. Join them with `"/"`, ordered top-to-bottom then left-to-right by box centre. Drop components with no names.
  4. Polygon: outer contour (`cv2.findContours`, `RETR_EXTERNAL`) → `approxPolyDP(eps=2)`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: room polygons named from labels`

---

### Task 8: Sweet Home 3D export, bundled models, Java load check

**Files:**
- Create: `tools/extract_sh3d_assets.py`, `src/floorplan/assets/*`, `src/floorplan/export_sh3d.py`, `tools/Sh3dCheck.java`
- Test: `tests/test_export_sh3d.py`

**Interfaces:**
- Consumes: `Plan` in metres (Task 1).
- Produces: `write_sh3d(plan: Plan, path: str) -> None` (raises `ValueError` if `plan.units != "m"`).

Facts verified against SH3D 7.5 on this machine:
- A ZIP with only `Home.xml` plus model entries opens in the GUI and in `new HomeFileRecorder(0, false, null, false, true).readHome(path)`. The default `HomeFileRecorder()` refuses it ("Missing entry Home"); that's fine.
- The `model` attribute is a ZIP entry name (e.g. `models/door.obj`).
- All four models are single OBJ files (no MTL) in `Furniture.jar` at `com/eteks/sweethome3d/io/resources/{door,frontDoor,doubleFrenchWindow126x200,window85x123}.{obj,png}`.

Catalog attributes (from SH3D's own save), to go in `assets/catalog.json`:

| kind | catalogId | name | width | depth | height | elevation | wallThickness | wallDistance | sash elements |
|---|---|---|---|---|---|---|---|---|---|
| door | eTeks#door | Door | 91.44 | 14.605 | 208.28 | 0 | 0.5135228 | 0.0684697 | `xAxis='0.054680664' yAxis='0.5819925' width='0.89129484' startAngle='0.0' endAngle='-1.5707964'` |
| front door (door + exterior) | eTeks#frontDoor | Front door | 101.5 | 23.0 | 208.5 | 0 | 0.7826087 | 0 | `xAxis='0.049261082' yAxis='0.7826087' width='0.9014778' startAngle='0.0' endAngle='-1.5707964'` |
| double_door | eTeks#doubleFrenchWindow126x200 | Double French window | 132.08 | 34.29 | 209.868 | 10.795 | 0.7290755 | 0 | `xAxis='0.015142337' yAxis='0.7290755' width='0.48076922' startAngle='0.0' endAngle='-1.5707964'` and `xAxis='0.984252' yAxis='0.7290755' width='0.48076922' startAngle='3.1415927' endAngle='4.712389'` |
| window | eTeks#window85x123 | Small window | 91.44 | 34.29 | 133.985 | 86.995 | 0.7290755 | 0 | `xAxis='0.021872265' yAxis='0.7290755' width='0.9405074' startAngle='0.0' endAngle='-1.5707964'` |

All four take `creator='eTeks' license='GNU GPL / CC-BY' movable='false' cutOutShape='M0,0 v1 h1 v-1 z' wallCutOutOnBothSides='true'`.

- [ ] **Step 1: Assets.** `tools/extract_sh3d_assets.py <Furniture.jar> <out_dir>` copies the 8 files listed above. Run it into `src/floorplan/assets/`, write `catalog.json` from the table, and `LICENSE.txt` noting the models are from Sweet Home 3D's default catalogue (GNU GPL / CC-BY, © eTeks).
- [ ] **Step 2: `tools/Sh3dCheck.java`.** `main(path)`:
  - reads with `new HomeFileRecorder(0, false, null, false, true).readHome(path)`;
  - prints one line `walls=N rooms=N doors=N joined=N height=H` (`joined` = walls with a non-null `wallAtStart` or `wallAtEnd`);
  - prints one line per room `room <name> <area m², String.format("%.1f")>`, with stdout in UTF-8;
  - exits 1 on exception.
  
  Run with `java -Djava.awt.headless=true -Dstdout.encoding=UTF-8 -cp "$SH3D_LIB/*" tools/Sh3dCheck.java file.sh3d`.
- [ ] **Step 3: Write the failing tests**

```python
SH3D_LIB = ...  # from `flatpak info --user --show-location com.sweethome3d.Sweethome3d` + /files/lib/sweethome3d/lib; skip test if absent

def _plan():
    return Plan(walls=[Wall("w0", (0, 0), (4, 0), 0.15, "w3", "w1"), Wall("w1", (4, 0), (4, 3), 0.15, "w0", "w2"),
                       Wall("w2", (4, 3), (0, 3), 0.15, "w1", "w3"), Wall("w3", (0, 3), (0, 0), 0.15, "w2", "w0")],
                openings=[Opening("o0", "door", "w0", (2, 0), 0.9, 0.0, True), Opening("o1", "window", "w1", (4, 1.5), 1.2, math.pi / 2, True),
                          Opening("o2", "double_door", "w2", (2, 3), 1.6, math.pi, True)],
                rooms=[Room("Entré & Køkken", [(0, 0), (4, 0), (4, 3), (0, 3)])],
                wall_height=2.3, scale_px_per_m=100, units="m")

def test_xml_contents(tmp_path):
    p = tmp_path / "a.sh3d"; write_sh3d(_plan(), str(p))
    z = zipfile.ZipFile(p); xml = z.read("Home.xml").decode("utf-8")
    root = ET.fromstring(xml)
    assert root.get("wallHeight") == "230.0"
    w = root.findall("wall"); assert len(w) == 4 and w[1].get("xStart") == "400.0" and w[0].get("thickness") == "15.0"
    assert w[0].get("wallAtEnd") == "w1"
    assert root.find("room").get("name") == "Entré & Køkken"
    dw = root.findall("doorOrWindow")
    assert {d.get("catalogId") for d in dw} == {"eTeks#frontDoor", "eTeks#window85x123", "eTeks#doubleFrenchWindow126x200"}
    for d in dw: assert d.get("model") in z.namelist()

def test_wrong_units_rejected(tmp_path):
    with pytest.raises(ValueError): write_sh3d(replace(_plan(), units="px"), str(tmp_path / "x.sh3d"))

@pytest.mark.skipif(not SH3D_LIB, reason="Sweet Home 3D not installed")
def test_sweet_home_3d_loads_it(tmp_path):
    p = tmp_path / "a.sh3d"; write_sh3d(_plan(), str(p))
    out = subprocess.run(["java", "-Djava.awt.headless=true", "-Dstdout.encoding=UTF-8", "-cp", f"{SH3D_LIB}/*", "tools/Sh3dCheck.java", str(p)],
                         capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert out.returncode == 0, out.stderr
    assert "walls=4 rooms=1 doors=3 joined=4 height=230.0" in out.stdout
    assert "room Entré & Køkken 12.0" in out.stdout
```

- [ ] **Step 4: Run** `pytest tests/test_export_sh3d.py -v` → FAIL.
- [ ] **Step 5: Implement `write_sh3d`.** Build the XML with `xml.etree.ElementTree` (it handles escaping). Values in cm formatted with `repr(float)`, e.g. `"400.0"`.
  - Root: `<home version='7400' camera='topCamera' wallHeight=…>`.
  - Walls first, then doorOrWindow pieces, then rooms (`areaVisible='true' ceilingFlat='true'`, one `<point>` per vertex).
  - Door kind `door` with `exterior=True` uses the front-door row; `door` otherwise uses the door row.
  - Each piece: `width` = opening width (cm); `height`/`elevation` from the catalog; `angle` = opening angle.
  - `depth` = wall thickness / `wallThickness` ratio, so the wall part of the model matches the wall.
  - Offset the centre so the model's wall part sits on the wall centre line: local y of the wall-part centre is `c = -depth/2 + wallDistance·depth + wallThickness·depth/2`, so `x = cx + sin(angle)·c`, `y = cy − cos(angle)·c`.
  - Copy the sash elements verbatim.
  - Model entries go in as `models/<file>.obj`, icons as `icons/<file>.png` (`icon` attribute). Each used model is written once.
- [ ] **Step 6: Run** `pytest tests/test_export_sh3d.py -v` → PASS (the Java test takes about 10 s).
- [ ] **Step 7: Commit** `feat: Sweet Home 3D export with bundled door and window models`

---

### Task 9: CLI, pipeline, debug overlay, golden test

**Files:**
- Create: `src/floorplan/cli.py`, `src/floorplan/debug.py`
- Test: `tests/test_cli.py`, `tests/test_golden.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `convert(image_path: str, out_path: str, scale: float | None = None, height: float | None = None, debug: bool = False) -> Plan` (metre plan). Writes `out_path` (.sh3d) and `out_path` with `.json` suffix. With `debug`, also writes `…-debug.png`.
  - `main(argv: list[str] | None = None) -> int`: `floorplan2sh3d IMAGE [-o OUT] [--scale PX_PER_M] [--height M] [--debug]`; default OUT = image stem + `.sh3d`. On `ScaleError` it prints the message to stderr and returns 2.
  - `draw_overlay(gray: np.ndarray, plan_px: Plan) -> np.ndarray`: walls as red centre lines, openings colour-coded by kind, room names at polygon centroids.

- [ ] **Step 1: Write the failing tests**

```python
def test_cli_scale_error_without_labels(tmp_path, capsys):
    img = tmp_path / "p.png"; cv2.imwrite(str(img), render(replace(BOX_PLAN, labels=[])))
    assert main([str(img), "-o", str(tmp_path / "p.sh3d")]) == 2
    assert "--scale" in capsys.readouterr().err

def test_cli_with_explicit_scale_and_height(tmp_path):
    img = tmp_path / "p.png"; cv2.imwrite(str(img), render(replace(BOX_PLAN, labels=[])))
    assert main([str(img), "-o", str(tmp_path / "p.sh3d"), "--scale", "100", "--height", "2.4", "--debug"]) == 0
    plan = Plan.from_json((tmp_path / "p.json").read_text())
    assert plan.units == "m" and plan.wall_height == 2.4
    assert (tmp_path / "p-debug.png").exists()

# tests/test_golden.py
def test_reference_plan(tmp_path):
    plan = convert("tests/fixtures/edc_stueplan.png", str(tmp_path / "ref.sh3d"))
    xs = [c for w in plan.walls for c in (w.start[0], w.end[0])]; ys = [c for w in plan.walls for c in (w.start[1], w.end[1])]
    t = plan.walls[0].thickness
    assert abs((max(xs) - min(xs) - t) - 7.79) / 7.79 < 0.03     # outer centre-line extent minus one thickness = interior
    assert abs((max(ys) - min(ys) - t) - 5.71) / 5.71 < 0.03
    assert plan.wall_height == 2.30
    names = sorted(r.name for r in plan.rooms)
    assert names == sorted(["Køkken/Stue", "Bad", "Entre"]) or names == sorted(["Køkken/Stue", "Bad", "Entré"])
    kinds = sorted(o.kind for o in plan.openings)
    assert kinds.count("window") == 2 and kinds.count("double_door") == 1 and kinds.count("door") == 3
    front = [o for o in plan.openings if o.kind == "door" and o.exterior]
    assert len(front) == 1
```

The spec says "all 4 rooms". The kitchen and living room are one open space, so it yields 3 room polygons covering 4 named rooms; that's the agreed behaviour. Whether OCR reads `Entré` or `Entre` depends on Tesseract; accept both.

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement `convert`:** load_gray → wall_mask → read_words + parse_labels → scale (`--scale` overrides) → vectorize_walls → detect_openings → detect_rooms → `Plan(px)` with height (`--height` > label > 2.5) → debug overlay → `to_metres()` → write JSON + sh3d.
- [ ] **Step 4: Run** `pytest -v` (the whole suite) → all PASS.
- [ ] **Step 5: Manual check:**
  - Run `floorplan2sh3d tests/fixtures/edc_stueplan.png -o out/edc.sh3d --debug`, then `java … tools/Sh3dCheck.java out/edc.sh3d`.
  - Look at `out/edc-debug.png`.
  - Open in the app with `flatpak run com.sweethome3d.Sweethome3d out/edc.sh3d` and screenshot the window: `xwd -root -silent | ffmpeg -i - shot.png`, then crop to the window. Capturing the window alone with `xwd -id` comes out blank. Confirm walls, openings and rooms in both the 2D and 3D views.
- [ ] **Step 6: Commit** `feat: floorplan2sh3d CLI with golden test on reference plan`
