# Listing link → Sweet Home 3D Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Paste a listing link from a big Danish real estate site (in a small window or on the command line) and get one `.sh3d` with all its floor plans side by side, named after the address.

**Architecture:** A `floorplan.listing` package fetches the page (urllib), finds the floor plan images with a reader per page style (schema.org, Nybolig/Estate, danbolig, RealMæglerne) or a fallback that classifies every image, reads the address from the page's structured data, downloads (rendering SVG), runs the existing pipeline per image, and merges the floors with `floorplan.merge`. `floorplan.gui` is a thin Tkinter layer over `convert_listing`; `floorplan2sh3d <link>` is the same without a window.

**Tech Stack:** Python 3.12 stdlib (urllib, html, json, re, tkinter, threading), Pillow (thumbnails), OpenCV/numpy (existing pipeline), PyGObject Rsvg + cairo (system, for SVG), pytest.

**Spec:** `docs/superpowers/specs/2026-12-11-listing-link-gui-design.md`

## Global Constraints

- No new pip dependencies. Tkinter comes from `sudo apt install python3-tk`; Rsvg/cairo from the system (`gi`), reached through the venv's system site-packages.
- No test uses the network. HTTP goes through a `get: Callable[[str], Response]` parameter that tests replace.
- Real listing pages and images are never committed. Reader tests use hand-written HTML snippets containing only the markup the reader relies on.
- Output for a link: `plans/out/<address>/` containing `<address>.sh3d`, `<address>.json`, `plan-N.png`, `plan-N-debug.png`. Re-running the same address replaces that folder's contents.
- Folder mode: `plans/<name>.png` → `plans/out/<name>/<name>.sh3d|.json|-debug.png`. Single-image mode unchanged.
- Floors side by side, left to right in site order, top edges aligned, 2 m gap between bounding boxes; each gets a label (site caption, else `Plan N`).
- Never bypass bot protection; Boligsiden/Boliga links: one plain request following redirects; if it lands elsewhere, continue and say `Boligsiden link: using the agent's page <url>`; if blocked, tell the user to paste the agent's link.
- Window texts and messages in English (as the CLI today).
- Commit steps are left to the user's say-so: each task ends with the full test run instead.

## Review Focus

- Address containing `/` or site junk (`Bovang 6, , 2660 …`) → a clean, safe folder name. Test in Task 5.
- Converting the same listing twice, where the second time has fewer floors → no leftover `plan-3.png` from the first run. Test in Task 8.
- No network / timeout / 404 → one plain-language error, never a traceback in the window. Test in Task 8 (and Task 9 for the window).
- One floor fails (no scale) while others convert → file still written, failed floor listed with reason. Test in Task 8.
- Link pasted with spaces around it or without `https://` → still works. Test in Task 8.

---

### Task 1: Folder mode writes a subfolder per home

**Files:**
- Modify: `src/floorplan/cli.py` (folder branch of `main`)
- Test: `tests/test_cli.py` (update the three folder tests)

**Interfaces:**
- Produces: folder mode output path `Path(args.output or src / "out") / img.stem / (img.stem + ".sh3d")`.

- [ ] **Step 1: Update tests** — in `test_cli_folder_converts_every_image_into_out`, expect `out / stem / f"{stem}.sh3d"`, `.json`, `-debug.png` for `a` and `b`; `test_cli_folder_with_output_folder` expects `tmp_path / "results" / "a" / "a.sh3d"`; `test_cli_folder_keeps_going_after_a_failure` expects `out / "good" / "good.sh3d"`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_cli.py -q` — expected: those 3 FAIL.
- [ ] **Step 3: Implement** the path change; the summary line prints the output root (`<folder>/out`), not a subfolder.
- [ ] **Step 4: Run** `.venv/bin/pytest -q` — all pass. Update README folder section to the new layout.

### Task 2: Read the other measurement styles

**Files:**
- Modify: `src/floorplan/ocr.py` (`parse_labels`)
- Test: `tests/test_ocr.py`

**Interfaces:**
- Consumes/produces: unchanged `parse_labels(words: list[Word]) -> Labels`; `lengths` values are always metres.

- [ ] **Step 1: Write failing tests** (word helper `W(text, x, y)` as in `test_parse_labels_classifies`; neighbours on the same line, 45 px apart):

```python
def test_metres_with_unit():           # RealMæglerne
    lab = parse_labels([W("7,54m", 100, 100), W("H:2,57m", 300, 300)])
    assert [v for v, _ in lab.lengths] == [7.54] and lab.height_m == 2.57

def test_plain_centimetres():          # home, Nybolig, EDC
    lab = parse_labels([W("754", 100, 100), W("H:300", 300, 300), W("42", 500, 500), W("5000", 600, 600)])
    assert [v for v, _ in lab.lengths] == [7.54] and lab.height_m == 3.0   # 42 and 5000 out of range 50–3000

def test_centimetres_with_unit_word(): # LokalBolig
    lab = parse_labels([W("230", 100, 100), W("CM", 145, 100), W("Loftshøjde", 300, 300), W("230", 345, 300), W("CM", 390, 300)])
    assert [v for v, _ in lab.lengths] == [2.30] and lab.height_m == 2.30
```
  The existing `test_parse_labels_classifies` (with `H` `:` `2,30`) must keep passing.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_ocr.py -q` — the 3 new tests FAIL.
- [ ] **Step 3: Implement.** A length is `\d{1,2},\d{2}` optionally followed by `m` (metres), or `\d{2,4}` with value 50–3000 (centimetres), optionally followed by a `CM`/`cm` word directly right of it (that word is consumed, not a name). A value is a height when it is written `H:<value>` in one word, or its nearest left neighbour is `H`/`H:` (today's rule) or `Loftshøjde`/`Loftshøjde:`. Values with a decimal comma are metres; integers are centimetres.
- [ ] **Step 4: Run** `.venv/bin/pytest -q` — all pass (golden reference tests included, if the reference image is present).

### Task 3: Per-wall height and labels in the model and exporter

**Files:**
- Modify: `src/floorplan/model.py`, `src/floorplan/export_sh3d.py`, `tools/Sh3dCheck.java`
- Test: `tests/test_model.py`, `tests/test_export_sh3d.py`

**Interfaces:**
- Produces: `Wall.height: float | None = None` (metres; `None` = plan's `wall_height`); `@dataclass class Label: text: str; position: Pt`; `Plan.labels: list[Label] = field(default_factory=list)` (last field). `Plan.from_json` accepts JSON without `labels` (old files) and with it. `to_metres` scales label positions.
- Exporter writes `<wall … height="<w.height or plan.wall_height in cm>">` and per label `<label id="label{i}" text="…" x="…" y="…"/>` (cm), after rooms.
- `Sh3dCheck.java` appends ` labels=<n>` to its summary line and prints `label <text>` per label.

- [ ] **Step 1: Write failing tests:** `test_json_roundtrip_with_labels_and_wall_height` (Plan with one `Label("Stueplan", (2, 5))` and a wall with `height=2.6` survives `to_json`/`from_json`); `test_from_json_without_labels` (old JSON → `labels == []`); `test_to_metres_scales_labels` (label at (200, 100) px with scale 100 → (x−ox)/100); `test_wall_height_and_labels_in_xml` (wall with `height=2.6` → `height="260.0"`, other walls `230.0`; one `label` element with `text="Stueplan"`, `x="200.0"`, `y="500.0"`); extend `test_sweet_home_3d_loads_it` with a label and assert `"label Stueplan"` in stdout.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_model.py tests/test_export_sh3d.py -q` — new tests FAIL.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run** `.venv/bin/pytest -q` — all pass, including the Java load check if Sweet Home 3D is installed.

### Task 4: Pipeline split and side-by-side merge

**Files:**
- Modify: `src/floorplan/cli.py` (extract `analyse`)
- Create: `src/floorplan/merge.py`
- Test: `tests/test_merge.py`

**Interfaces:**
- Produces: `cli.analyse(image_path: str, scale: float | None = None, height: float | None = None) -> tuple[Plan, np.ndarray]` — the pixel plan and the normalised grey image (for `draw_overlay`); `convert` is rewritten on top of it, behaviour unchanged.
- Produces: `merge.merge_side_by_side(floors: list[tuple[Plan, str]], gap_m: float = 2.0) -> Plan` — input plans in metres with their captions.

- [ ] **Step 1: Write failing tests** in `tests/test_merge.py` using two hand-built metre plans (A: 4×3 m box as in `test_export_sh3d._plan`, `wall_height=2.3`; B: 6×5 m box, `wall_height=2.5`, one room, one opening):
  - `test_second_floor_starts_after_gap`: B's min x == 4 + 2.0 (A's max x + gap); both min y == 0.
  - `test_ids_unique_and_references_follow`: all wall ids unique; B's walls are `f2-…`, B's opening `wall_id` and `wall_at_start/end` point at `f2-…` ids that exist.
  - `test_each_wall_keeps_its_floor_height`: A walls `height == 2.3`, B walls `2.5`.
  - `test_labels_under_each_floor`: labels `["Stueplan", "1. sal"]`, each label's x at its floor's bbox centre, y = floor's max y + 0.8.
  - `test_single_floor_is_unchanged_plus_label`: geometry equals input (up to the 0,0 shift), one label.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_merge.py -q` — FAIL (no module).
- [ ] **Step 3: Implement** `analyse` and `merge_side_by_side`. The bbox is over wall endpoints and room points. Merged plan: `wall_height` = first floor's, `scale_px_per_m` = first floor's, `source_image` = `"; "`-joined, `units="m"`.
- [ ] **Step 4: Run** `.venv/bin/pytest -q` — all pass.

### Task 5: Listing basics — fetch, page, address, name

**Files:**
- Create: `src/floorplan/listing/__init__.py`, `src/floorplan/listing/fetch.py`, `src/floorplan/listing/address.py`
- Test: `tests/test_listing_fetch.py`, `tests/test_listing_address.py`

**Interfaces:**
- Produces in `listing/__init__.py`: `@dataclass PlanImage: url: str; caption: str | None = None`; `class ListingError(Exception)` (message shown to the user as is).
- Produces in `fetch.py`: `@dataclass Response: url: str; status: int; content_type: str; body: bytes` with `.text` (UTF-8, errors replaced); `http_get(url: str, timeout: float = 30) -> Response` (urllib, follows redirects, browser-like `User-Agent`, returns 4xx/5xx as a Response rather than raising; raises `ListingError("Could not reach <host>: <reason>")` on network errors); `is_bot_check(r: Response) -> bool` (status 403/503 and body contains `challenges.cloudflare.com` or `Just a moment`); `AGGREGATORS = ("boligsiden.dk", "boliga.dk")`; `host(url) -> str` (without `www.`).
- Produces in `address.py`: `listing_address(html: str) -> str | None`; `safe_name(name: str) -> str`; `name_from_url(url: str) -> str`.

- [ ] **Step 1: Write failing tests.** `test_listing_address.py`, one test per row (HTML = a `<title>`, optional `og:title` meta, and the given PostalAddress JSON object(s) inside a `<script>`):

| Title / og:title | PostalAddress objects | Expected |
|---|---|---|
| `Til salg - Birkevænget 10, Lindved, 7100 Vejle - Nybolig` | street `Birkevænget 10`, 7100, locality `Vejle` | `Birkevænget 10, 7100 Vejle` |
| `Villa til salg: Udsigten 13, 2980 Kokkedal` | first: `Niverød Kongevej 5`, 2990 Nivå; second: `Udsigten 13`, 2980 Kokkedal | `Udsigten 13, 2980 Kokkedal` |
| `Venslevvej 7A, Hyllested - Villa til Salg \| danbolig` | `Venslevvej 7A, Hyllested`, 4261, `Dalmose` | `Venslevvej 7A, Hyllested, 4261 Dalmose` |
| `Jakob Knudsens Vej 24, 7400 Herning til salg` | `Jakob Knudsens Vej 24, 7400 Herning`, 7400, Herning | `Jakob Knudsens Vej 24, 7400 Herning` |
| `Pilevej 22, Struer - Villa til salg` | `Pilevej 22`, 7600, `addressRegion` Struer, no locality | `Pilevej 22, 7600 Struer` |
| title `135-0651 Bovang 6 - CHARMERENDE VILLA …`, og:title `Bovang 6, , 2660 Brøndby Strand` | `Bovang 6, `, 2660, no city | `Bovang 6, 2660 Brøndby Strand` |
| `Forside` | none | `None` |

  Also: `safe_name("Vestergade 12, 2. th/tv, 8000 Aarhus") == "Vestergade 12, 2. th-tv, 8000 Aarhus"`, `safe_name("  ") == "listing"`; `name_from_url("https://x.dk/bolig/villa/7400/jakob-knudsens-vej-24/45-X0002469") == "jakob-knudsens-vej-24 45-X0002469"` (last two non-empty path parts). `test_listing_fetch.py`: `is_bot_check` true for `Response(url, 403, "text/html", b"<title>Just a moment...</title>")`, false for a 200 page and for a plain 404; `host("https://www.edc.dk/x") == "edc.dk"`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_listing_address.py tests/test_listing_fetch.py -q` — FAIL.
- [ ] **Step 3: Implement.** Address objects: every flat JSON object (`\{[^{}]*"streetAddress"[^{}]*\}`) that parses. Pick the one whose street (text before the first comma) appears case-insensitively in the unescaped `<title>` or `og:title`, else the first. Street = `streetAddress` cut before the postcode if it contains it, trailing `, ` removed. City = `addressLocality`, else the word(s) after `<postcode> ` in og:title/title up to `,`/` - `/` til`/`|`, else `addressRegion`. Result `"<street>, <postcode> <city>"` (drop missing parts cleanly). `safe_name` replaces `/` and `\` with `-`, collapses whitespace, strips.
- [ ] **Step 4: Run** `.venv/bin/pytest -q` — all pass.

### Task 6: Site readers

**Files:**
- Create: `src/floorplan/listing/readers.py`
- Test: `tests/test_listing_readers.py`

**Interfaces:**
- Consumes: `PlanImage`.
- Produces: `schemaorg_plans(html: str) -> list[PlanImage]`, `nybolig_plans(html: str) -> list[PlanImage]` (Nybolig + Estate), `danbolig_plans(html: str) -> list[PlanImage]`, `realmaeglerne_plans(html: str) -> list[PlanImage]`, `edc_largest(url: str, html: str) -> str`, and `find_plans(url: str, html: str) -> list[PlanImage]`: the reader for the host (`edc.dk`, `home.dk`, `lokalbolig.dk` → schema.org; `nybolig.dk`, `estate.dk` → nybolig; `danbolig.dk`; `realmaeglerne.dk`), else schema.org; on EDC each URL passes through `edc_largest`. Results de-duplicated by URL, page order kept. `[]` when nothing found.

- [ ] **Step 1: Write failing tests**, one per reader, on small snippets copied in shape from the spec's table:
  - `test_schemaorg_list_of_image_objects` (EDC shape: `"layoutImage":[{"@type":"ImageObject","name":"","url":"https://billeder.edc.dk/a.jpg"},{…"url":".../b.jpg"}]`, repeated twice in the page) → 2 plans, captions `None`.
  - `test_schemaorg_plain_string_and_names` (LokalBolig shape: two FloorPlan objects `"name":"Plantegning","layoutImage":"https://…/1_2D_print.svg"` and `"name":"Carport",…`) → captions `["Plantegning", "Carport"]`.
  - `test_nybolig_slider` (`<div id="hero-slider-floorplan" …><ul class="slides"><li><img class="floorplan__drawing lazy" src="https://nybolig.mindworking.eu/api/…/True?bgcolor=F0F0E6&amp;dpi=72&amp;w=2100" srcset="…"></li>…</ul>`, two slides) → 2 URLs, each with `w=3000` and `bgcolor=ffffff`, `&amp;` unescaped.
  - `test_danbolig_floorplan2d` (`:floorplan2d="[{&quot;description&quot;: &quot;Stueplan&quot;, &quot;url&quot;: &quot;https://danbolig.mindworking.eu/x&quot;}]"`) → `[PlanImage("https://danbolig.mindworking.eu/x", "Stueplan")]`.
  - `test_realmaeglerne_blueprint_section` (section with two `data-src=".../6320252.jpg/xl"` images, followed by the map section containing another image) → only the 2.
  - `test_edc_largest` (page referencing `<id>_Size100x67.jpg`, `<id>_Size1920x1080.jpg`, `<id>_Size620x414.jpg`) → the 1920 one; unknown id → URL unchanged.
  - `test_find_plans_dispatch` (Estate URL + Nybolig snippet → 2; unknown host + schema.org snippet → found; unknown host + nothing → `[]`).
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_listing_readers.py -q` — FAIL.
- [ ] **Step 3: Implement.** Schema.org: at each `"layoutImage"\s*:`, decode the value with `json.JSONDecoder().raw_decode`; a value is a string, an object with `url`/`contentUrl`, or a list of those; caption = an ImageObject's non-empty `name`, else the `"name":"…"` that precedes the key inside the same object (no `{`/`}` between). danbolig: `html.unescape` the attribute value, `json.loads`, take `url` and `description`. Nybolig/RealMæglerne: regex the section, then `src`/`data-src` attributes; `html.unescape`; Nybolig query rewritten with `urllib.parse`.
- [ ] **Step 4: Run** `.venv/bin/pytest -q` — all pass.

### Task 7: Image download, SVG rendering, fallback classifier

**Files:**
- Create: `src/floorplan/listing/images.py`
- Test: `tests/test_listing_images.py`

**Interfaces:**
- Consumes: `Response`, `PlanImage`, `image.wall_mask`.
- Produces: `save_image(r: Response, dest: Path) -> Path` (writes PNG at `dest.with_suffix(".png")`; SVG detected by content type containing `svg` or body starting with `<?xml`/`<svg` → rendered with Rsvg to 3000 px wide on white; raster via Pillow, converted to RGB on white if it has alpha; raises `ListingError("Not an image: <url>")` otherwise); `looks_like_plan(img_bgr: np.ndarray) -> bool`; `candidate_images(url: str, html: str) -> list[str]` (absolute URLs from `<img src|data-src|srcset>`, `og:image`, and quoted `https://…\.(jpe?g|png|webp|svg)` strings; de-duplicated; at most 60).

- [ ] **Step 1: Write failing tests:** `test_save_png_and_jpeg` (bytes made with Pillow → PNG of same size); `test_save_svg_renders_white_background` (a 100×50 SVG with one black rect → PNG 3000 px wide, corner pixel white, rect area dark); `test_not_an_image` → `ListingError`; `test_looks_like_plan` (True for `render(BOX_PLAN)` from `tests/synth.py`; False for `np.random.default_rng(0).integers(0, 255, (800, 1200, 3), np.uint8)` and for an all-white image); `test_candidate_images` (relative `src` made absolute, srcset entries split, duplicates once, cap 60).
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_listing_images.py -q` — FAIL.
- [ ] **Step 3: Implement.** `looks_like_plan`: long side ≥ 600 px, mean HSV saturation < 40, ≥ 50 % pixels with grey value > 200, wall mask covering 0.3–25 % of the image (thresholds may be tuned on the saved real plans, keeping the tests green).
- [ ] **Step 4: Run** `.venv/bin/pytest -q` — all pass.

### Task 8: `convert_listing` and `floorplan2sh3d <link>`

**Files:**
- Create: `src/floorplan/listing/convert.py`
- Modify: `src/floorplan/cli.py` (link branch)
- Test: `tests/test_listing_convert.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: everything above.
- Produces:

```python
@dataclass
class FloorResult:
    caption: str          # site caption or "Plan N"
    image: Path           # plan-N.png
    ok: bool
    reason: str = ""      # why it was skipped

@dataclass
class ListingResult:
    name: str
    folder: Path
    sh3d: Path | None     # None when no floor converted
    floors: list[FloorResult]
    note: str = ""        # e.g. "Boligsiden link: using the agent's page <url>"

def convert_listing(url: str, out_root: Path = Path("plans/out"), height: float | None = None,
                    progress: Callable[[str], None] = lambda m: None,
                    get: Callable[[str], Response] = http_get) -> ListingResult
def describe(result: ListingResult) -> list[str]   # lines for the window and the CLI
```

- [ ] **Step 1: Write failing tests** with a fake `get` serving a dict of URL → Response; images are `render(BOX_PLAN)` PNG bytes (and one with `labels=[]`, which fails with ScaleError):
  - `test_two_floors_one_file`: Estate-style page with two slides → `folder == out_root / "Skæring Have 10, 8250 Egå"`, sh3d exists, JSON has walls from both (ids `f1-`/`f2-`), `plan-1.png`, `plan-1-debug.png`, `plan-2.png` exist, both floors `ok`.
  - `test_failed_floor_is_reported`: second image unreadable → sh3d written from floor 1, floor 2 `ok=False`, reason mentions `--scale` / scale.
  - `test_rerun_replaces_folder`: run with two floors, then the same address with one → no `plan-2.png` left.
  - `test_bot_check_message`: `https://www.boligsiden.dk/adresse/x` → 403 challenge → `ListingError` whose message says to open the listing on Boligsiden and paste the agent's link.
  - `test_aggregator_redirect_note`: get returns a Response whose `url` is an Estate page → result `note == "Boligsiden link: using the agent's page <estate url>"`.
  - `test_link_cleanup`: `"  www.estate.dk/villa/…  "` is fetched as `https://www.estate.dk/villa/…`.
  - `test_network_error`: get raises `ListingError("Could not reach …")` → propagates unchanged.
  - `test_no_plans`: page without plans, no candidate images → `ListingError("No floor plans found on this page.")`.
  - `test_fallback_used_for_unknown_site`: unknown host, page with two `<img>` (one plan, one random-noise photo) → one floor.
  - `test_cli_link`: `main(["https://www.estate.dk/…", "-o", str(tmp_path)])` with `http_get` monkeypatched → 0, prints `describe` lines.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_listing_convert.py -q` — FAIL.
- [ ] **Step 3: Implement.** Order: clean link (strip, add `https://`) → `get` → bot check → (aggregator host and final URL still on the aggregator → same ListingError as the bot check) → `find_plans`, else fallback (download candidates, keep `looks_like_plan`) → name = `safe_name(listing_address(html) or name_from_url(url))` → replace folder (`shutil.rmtree` only `out_root / name`, never `out_root`; name never empty) → per floor: download, `analyse`, debug image, `to_metres`; catch `ScaleError`/`ValueError` per floor → merge successful floors → write `.json` and `.sh3d`. Progress messages: `Fetching <host>…`, `Found N floor plans`, `Converting plan i of N…`, `Wrote <file>`. `describe` lines: name; per floor `✓ <caption>` / `✗ <caption>: <reason>`; `Wrote <path>: N floors, W walls, D doors, Wi windows, rooms: …` or `No floor plan could be converted.`; the note first if present. CLI: an `image` argument starting with `http://`, `https://` or `www.` takes this path, `-o` = out root, `--height` passed through; `ListingError` → stderr, exit 2; exit 2 also when `sh3d is None`.
- [ ] **Step 4: Run** `.venv/bin/pytest -q` — all pass.

### Task 9: The window

**Files:**
- Create: `src/floorplan/gui.py`
- Modify: `pyproject.toml` (`floorplan2sh3d-gui = "floorplan.gui:main"`), `README.md` (setup line `python3-tk`, a "From a listing link" section incl. Boligsiden/Boliga behaviour and the site list)
- Test: `tests/test_gui.py`

**Interfaces:**
- Consumes: `convert_listing`, `describe`, `ListingError`.
- Produces: `class App(tk.Tk)` with `__init__(self, convert=convert_listing, out_root=Path("plans/out"))`, method `start(url: str) -> None` (runs `convert` in a `threading.Thread`, progress and result through a `queue.Queue` polled with `after(100)`), `open_in_sweet_home_3d(path: Path) -> None` (Flatpak `com.sweethome3d.Sweethome3d` if `flatpak info` succeeds, else `xdg-open`), `main() -> None`.

Layout per the spec sketch: link entry + Convert button (also on Enter); name line; row of thumbnails (160 px, from `FloorResult.image`) each with `✓ caption` or `✗ caption: reason`; status text (progress, then `describe` lines); `Open in Sweet Home 3D` and `Open folder` buttons, disabled until a file is written. Convert is disabled while running. Any exception from `convert` shows its message (ListingError as is; anything else as `Something went wrong: <error>`).

- [ ] **Step 1: Write failing tests** (module-level `pytest.mark.skipif(not os.environ.get("DISPLAY"))`; `tkinter` import guarded with `pytest.importorskip`): `test_window_shows_result` — App with a stub `convert` returning a `ListingResult` with two floors (real small PNGs in `tmp_path`), `start("https://x")`, pump `update()` until done (≤ 5 s) → name label text is the name, status contains `Wrote`, open buttons enabled; `test_window_shows_error` — stub raises `ListingError("No floor plans found on this page.")` → status shows it, open buttons disabled.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_gui.py -q` — FAIL (or SKIP if no display: then install `python3-tk` and run in the desktop session).
- [ ] **Step 3: Implement** `gui.py`, entry point, `pip install -e .` again for the new script, README.
- [ ] **Step 4: Run** `.venv/bin/pytest -q` — all pass.

### Task 10: Live check on every site

No code unless a check fails (then fix the reader, add the failing shape to its test, rerun).

- [ ] **Step 1:** For one current listing on each of EDC, home, Nybolig, danbolig, Estate, RealMæglerne, LokalBolig (find via each site's search page), run `.venv/bin/floorplan2sh3d <link>` and record: address name, plans found, floors converted. Expected: correct address; plans found ≥ 1 on every site; the `.sh3d` opens in Sweet Home 3D.
- [ ] **Step 2:** One Boligsiden and one Boliga listing link (user-approved): record whether it redirected (note shown) or was blocked (message shown).
- [ ] **Step 3:** Launch `.venv/bin/floorplan2sh3d-gui`, convert one listing, press both open buttons.
- [ ] **Step 4:** Report the table to the user, including what detection still misses (input for the next project).
