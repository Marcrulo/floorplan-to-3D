# Floor plan image → Sweet Home 3D — design

Date: 2026-12-10
Status: draft, awaiting approval

## Intent

Take a floor plan image from a Danish real-estate listing (EDC, home, Boligsiden, …)
and turn it into a file that open-source software can show and edit in 3D.
The target program is **Sweet Home 3D** (installed locally via Flatpak,
`com.sweethome3d.Sweethome3d`, v7.5): it shows the plan and a walkable 3D view side by
side, and everything stays editable, so detection mistakes can be fixed by hand.

Reference input: the ground-floor plan ("Stueplan") of a terraced house from an EDC listing.
The image belongs to the listing's owner and is not part of the repository; tests that need it
look for it at `tests/fixtures/edc_stueplan.png` and are skipped when it is absent.

## Goals

- CLI: `floorplan2sh3d plan.png -o plan.sh3d` produces a `.sh3d` file that opens in
  Sweet Home 3D without errors.
- Walls with real thickness and positions in metres, including non-orthogonal walls
  (the slanted bathroom wall in the reference plan).
- Wall height read from the `H : 2,30` label when present, else default 2.50 m (or `--height`).
- Doors (single and double) and windows placed in their walls, so Sweet Home 3D cuts the holes.
- Rooms as floor polygons, named from the OCR'd labels (Stue, Køkken, Bad, Entré, …).
- Scale determined automatically from the metre labels on the plan (e.g. `7,79`, `5,71`).
- Also write the intermediate result as `plan.json` (walls, openings, rooms, scale, all in
  metres) so other exporters (IFC, glTF) can be added later without touching detection.
- `--debug` writes an overlay PNG of what was detected on top of the source image.

Success on the reference plan: overall outer dimensions within ±3 % of the labelled
7,79 × 5,71 m; all 4 rooms, both windows, and all doors present (front door,
double terrace door, bathroom door, entré→stue door); the result looks right in the
Sweet Home 3D 3D view.

## Non-goals (for now)

- Fetching images from listing URLs (the user saves the image file).
- Multiple storeys / linking floors. One image = one level.
- Stairs, terrace, kitchen and bathroom fixtures, furniture, the compass.
- Arbitrary drawing styles (hand sketches, coloured 3D-ish plans, photos of paper).
- Perfect output. Sweet Home 3D is the place for manual fixes.

## Anti-goals

- Output that looks plausible but has wrong scale (e.g. a 4 m room coming out as 6 m).
  If the scale cannot be determined with confidence, fail loudly and ask for `--scale`
  (pixels per metre), rather than guess.
- Walls that do not meet at corners (gaps/overlaps in 3D). Wall endpoints must be joined.

## Constraints / environment

- Python 3.12, OpenCV 5.0, NumPy, Pillow present. Tesseract 5 with `dan` + `eng` installed.
  Missing and allowed to add: `pytesseract`, `scikit-image`, `shapely`, `pytest`.
- Sweet Home 3D 7.5 reads a `.sh3d` file that is a ZIP containing a `Home.xml` entry
  (confirmed: its `DefaultHomeInputStream` reports `Missing entry "Home" or "Home.xml"`),
  so we write XML, not Java-serialized objects. SH3D units are centimetres; plan
  y-axis points down, like image coordinates.
- Reference for the XML structure: the example homes in
  `…/files/lib/sweethome3d/lib/Examples.jar` and the `HomeXMLHandler`/`HomeXMLExporter`
  classes in `SweetHome3D.jar` under the Flatpak install
  (`flatpak info --user --show-location com.sweethome3d.Sweethome3d`).
- Door/window 3D models come from SH3D's bundled default catalogue (`Furniture.jar`)
  and get embedded in the `.sh3d` ZIP.

## Approaches considered

1. **Classical image processing (OpenCV + Tesseract)**: chosen. Deterministic, offline,
   free, pixel-precise walls; well-suited to the consistent style of Danish listing plans.
   Weakness: other styles need tuning.
2. Vision LLM (e.g. Claude) returns structured JSON: robust to style, but coordinates
   are imprecise (walls don't meet), needs an API key and costs per plan. Could later be
   added just for room-label reading.
3. Pre-trained recognition model (CubiCasa5k etc.): heavy setup, aging research code,
   still needs vectorization of its pixel output.

Output format alternatives were IFC (heavier, fiddlier to edit) and plain glTF/OBJ
(not editable). Sweet Home 3D was chosen; the intermediate JSON keeps the others open.

## Design

Pipeline, each stage a separate module with a plain-data interface:

1. **Load & binarize**: grayscale, threshold "near black" (walls are solid black; the
   stove symbol is dark grey and must not count as wall).
2. **Wall mask**: morphological opening with a kernel larger than thin lines (1–3 px)
   and smaller than walls (~15–25 px) keeps thick walls and drops text, door arcs,
   window lines, furniture. Drop small blobs not connected to the wall network
   (stair arrow, compass).
3. **Wall vectorization**: skeletonize the mask, trace into polylines, simplify;
   thickness from the distance transform. Snap near-0°/90° segments to exact axis;
   keep genuinely diagonal ones. Merge collinear pieces and join endpoints into shared
   junctions.
4. **Openings**: find gaps between wall endpoints (about 0.6–2.5 m wide). Classify
   using thin-line pixels around the gap:
   - quarter-circle arc(s) nearby → door (two arcs → double door; arc gives swing side);
   - parallel thin lines inside the wall band → window;
   - nothing → open passage (no wall).
   Door and window gaps get a bridging wall so SH3D can cut the opening into it. This
   also covers doors between the ends of two different walls (entré → stue).
5. **OCR**: Tesseract (`dan`) on the original image to get words and positions.
   Metre labels match `\d+,\d{2}`; `H : x,xx` gives the height; other words are room names.
6. **Scale**: for each metre label, measure the free-space extent through the label
   along the axis parallel to its nearest wall (interior wall face to wall face) →
   px-per-metre candidate. Take the median of mutually consistent candidates (within ~5 %).
   Fewer than 2 consistent → error asking for `--scale`.
7. **Rooms**: free-space regions enclosed by walls plus bridged openings. Each region
   becomes a room polygon; its name is the label(s) inside it (an open kitchen/living
   area containing "Køkken" and "Stue" → one room "Køkken/Stue"). Outside space and
   regions without a label are skipped (this drops the terrace and the stair well).
8. **Export**: `plan.json` (metres), then `.sh3d` (ZIP with `Home.xml` + embedded door
   and window models, cm, wall height applied to all walls).

Code layout (Python package, `src/` layout, `pyproject.toml` with a console script):
`floorplan/{image,walls,openings,ocr,scale,rooms,model,export_sh3d,cli}.py`,
where `model.py` holds the dataclasses that make up `plan.json`.

## Testing

- Unit tests on **synthetic plans** drawn with OpenCV from a known plan (axis-aligned
  and diagonal walls, door arcs, windows, text labels), asserting recovered geometry
  within tolerance. This is what makes the detection testable without many real images.
- **Golden test** on the reference image against the success criteria above.
- **Load test**: a small Java check run with `/usr/bin/java` against `SweetHome3D.jar`
  that opens the generated `.sh3d` via SH3D's own reader and reports wall/room/door counts.
  This proves SH3D accepts the file without opening the GUI.

## Left to the builder

- Exact threshold/kernel values (derive from the reference image; scale kernels relative
  to detected wall thickness where possible).
- Which catalogue models to use for door, double door, window, and how to extract them.
- Skeleton tracing and simplification details.
- Door swing direction/hinge side: nice to have; a correctly placed door with wrong swing
  is acceptable in the first version.
