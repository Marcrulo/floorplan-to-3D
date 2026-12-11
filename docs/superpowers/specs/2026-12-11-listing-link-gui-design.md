# Listing link → Sweet Home 3D: design

## Intent

Today the user saves floor plan images from a listing by hand, renames them, and runs `floorplan2sh3d`.
They want a small desktop window instead: paste the link to a home on any of the big Danish real estate
sites, and get one Sweet Home 3D file for the whole home, named after its address.

## Goals

- Paste a listing link, press one button, get `<address>.sh3d` containing every floor plan of the home.
- Works on the big Danish agent sites: EDC, home, Nybolig, danbolig, Estate, RealMæglerne, LokalBolig.
- Links from other sites still give a result where possible (fallback, below).
- Fully automatic: no picking images. The user prefers a duplicate floor (e.g. the same plan with and
  without furniture) over a missed one.

## Non-goals

- Reading Boligsiden and Boliga pages. Both sit behind Cloudflare's bot check; the tool will not try to
  get past it or use their internal data services. See "Boligsiden and Boliga links" for what it does.
- Stacking floors as Sweet Home 3D levels. Floors are placed next to each other (the user's choice), which
  needs no alignment between floors.
- Choosing or editing which images are converted, or editing the name in the window.
- Improving wall, door, window and room detection on new plan styles (next project). Only measurement
  reading is widened here. Plans the converter still can't read are skipped and reported.

## Anti-goals

- A floor silently missing: every image found and every image skipped must be listed in the window.
- A frozen window while downloading and converting.
- Tests that depend on the network or on live listings (listings expire within weeks).

## Constraints

- Listing pages and images belong to their owners. Like `tests/fixtures/*.png`, real pages and images
  are never committed.
- Tkinter is not installed on the user's machine: setup gains `sudo apt install python3-tk` (the venv
  uses system site-packages). Pillow (already a dependency) provides thumbnails.
- No new heavy dependencies. HTTP and HTML parsing use the standard library.
- The converter handles one floor per image and stops with `ScaleError` when it can't read the scale.

## Approaches

- **A. Plain download + a small reader per site (chosen).** All seven sites put the floor plan image links
  in the downloaded HTML; a reader per page style extracts them. Fast, light, testable offline.
- **B. Hidden real browser (Playwright/Chromium).** Handles JS-only pages, but ~150 MB, seconds per
  listing, still needs per-site code, and still blocked by Boligsiden/Boliga. Not needed: no site needs JS.
- **C. Download every image and classify floor plans with the wall detector (chosen as fallback).**
  No per-site code, but slow, can let in site maps and 3D renders, and doesn't find the address.

The user picked A with C as fallback for sites without a reader.

## How the sites mark floor plans (checked 2026-12-11)

| Site | Floor plan images | Address |
|---|---|---|
| EDC, home, LokalBolig | schema.org `accommodationFloorPlan.layoutImage` (string or list, in JSON-LD or embedded JSON) | schema.org `streetAddress`/`postalCode`/`addressLocality`, else `og:title` |
| Nybolig, Estate (same platform) | `#hero-slider-floorplan` slides; `<img alt="plantegning" data-nav="floorplan">` | JSON-LD `streetAddress`; `og:title` "Til salg - Skæring Have 10, 8250 Egå - Estate Ejendomsmægler" |
| danbolig | `floorplan2d="[...]"` attribute: HTML-escaped JSON list with `description`, `width`, `height`, URL | JSON-LD `streetAddress` + `postalCode`; `og:title` |
| RealMæglerne | `<div class="content-section blueprint-content">` section ("Plantegning") | `og:title` "Bovang 6, , 2660 Brøndby Strand" |

These are starting points found on one listing per site; the builder confirms them on a few listings each.

Image details found while planning:

- EDC: the plain `…/<id>.jpg` URLs in `layoutImage` return 404; the page also references sized variants
  `…/<id>_Size1920x1080.jpg`, which work (1810×1279 for the sample). Use the largest `_SizeWxH` variant of
  the same id found in the page, else the plain URL.
- LokalBolig: plans are SVG (`…_2D_print.svg`, also through the `lokalbolig.io/e/1200w/` proxy). They are
  rendered to PNG, about 3000 px wide on a white background, with the system's librsvg through PyGObject
  (`gi.repository.Rsvg` + `cairo`), available in the venv via system site-packages. No new install.
- Nybolig/Estate: the `w=` query parameter picks the size (up to 3000); `bgcolor=ffffff` gives a white
  background (Nybolig defaults to beige `F0F0E6`).
- home: the page contains several `PostalAddress` objects (other listings too); the address is the one
  whose street appears in the page `<title>`.
- One image may hold several floors side by side (the EDC sample has Stueplan, 1. sal and Kælder in one
  image). It is converted as one plan; that already matches "floors next to each other".

### Measurement styles (added to this project)

The converter only reads `7,79`-style metre labels, so all five sample plans failed with `ScaleError`.
A throwaway experiment that also read the styles below found a scale on all five. This project adds them:

| Style | Seen on | Length | Height |
|---|---|---|---|
| metres | reference plan | `7,79` | `H : 2,30` |
| metres with unit | RealMæglerne | `7,54m` | `H:2,57m` |
| centimetres, no unit | home, Nybolig, EDC | `754` (50–3000) | `H:300`, `H:242` |
| centimetres with unit | LokalBolig | `230 CM` (two words) | `Loftshøjde: 230 CM` |

Better door, window and room detection on these styles is a separate, later project (agreed with the
user): today it finds walls well but misses many doors and room names on them.

## Design

### Flow

1. **Fetch** the page (urllib, browser-like `User-Agent`, timeout). A Cloudflare challenge page or a
   Boligsiden/Boliga host gives the "paste the agent's link" message.
2. **Read** with the reader for the host (`edc.dk`, `home.dk`, …), else try the schema.org reader, else
   fallback C. A reader returns the address and an ordered list of floor plan images (URL + optional
   caption such as "Stueplan" / "1. sal"). If a known site's reader finds no plans, fall back to C too.
3. **Download** each floor plan at the largest size the site offers (several sites take a size parameter
   in the URL, e.g. RealMæglerne `/xl`, Nybolig `w=3000`): the converter needs the measurement labels to
   be legible.
4. **Convert** each image with the existing pipeline (`convert`'s steps, to a `Plan` in metres). An image
   that fails (no scale, no walls) is skipped and listed with its reason.
5. **Merge** the converted floors into one plan, side by side, and write `<address>.sh3d` and `.json`.

### Boligsiden and Boliga links

The user's direction: use the redirect to the agent's page, and tell the user. The tool makes one ordinary
request for the pasted link and follows HTTP redirects. If it ends on another site (the agent's page, as
the aggregators' "go to the agent" links do), the flow continues from there and the window says
"Boligsiden link: using the agent's page <url>". If it ends on the Cloudflare challenge, the tool stops
and tells the user to open the listing on Boligsiden/Boliga, click through to the agent, and paste that
link. Untested so far which case a given link gives: the builder checks it on one live link each, with the
user's OK.

### Fallback C

Collect the page's image URLs (`<img src/srcset>`, `og:image`, image URLs in embedded JSON), skip small
ones, cap the count, download, and keep images that look like plans: mostly white/grey background, little
colour, and a wall mask of reasonable size (reuse `image.wall_mask`). The converter's own scale check then
weeds out what remains. Address: schema.org fields, else `og:title`/`<title>` cleaned up, else from the
URL path. Exact thresholds are the builder's call, tuned on the seven known sites' pages (which C must
also handle reasonably, as a check).

### Name

`<street and number>[, <floor/door>], <postcode> <city>`, e.g. `Skæring Have 10, 8250 Egå`, built from
structured address fields where present, else from `og:title` with site boilerplate removed ("Til salg -",
"- Nybolig", ", ," …). Characters not allowed in file names (`/`) are replaced. Danish letters are kept.

### Merging floors

Floors are placed left to right in the order the site lists them, top edges aligned, with a 2 m gap
between their bounding boxes. Each floor gets a Sweet Home 3D label under it: the site's caption if given,
else `Plan 1`, `Plan 2`, …. Wall and opening ids are prefixed per floor so they stay unique. Each wall
keeps its own floor's wall height (the `Plan` model currently has one `wall_height`; the builder chooses
between a per-wall height or per-floor groups in the merged output). One floor gives exactly what the
CLI gives today, plus the label.

### Output

```
plans/out/Skæring Have 10, 8250 Egå/
    Skæring Have 10, 8250 Egå.sh3d
    Skæring Have 10, 8250 Egå.json
    plan-1.jpg, plan-1-debug.png, plan-2.jpg, …     downloaded images and what was detected
```

Converting the same address again replaces the folder's contents.

Every home gets its own subfolder, also in the existing folder mode (`floorplan2sh3d plans/`): image
`plans/<name>.png` now gives `plans/out/<name>/<name>.sh3d`, `.json` and `-debug.png` (the user's
request). Single-image mode (`floorplan2sh3d plan.png`) is unchanged: output next to the image.
The existing reference result was moved to `plans/out/edc_stueplan/` by hand.

### Window (Tkinter)

```
┌ Floor plan → Sweet Home 3D ─────────────────────────────────┐
│ Link: [https://www.estate.dk/villa/8250/...       ] [Convert]│
│ Skæring Have 10, 8250 Egå                                    │
│ [thumb] Stueplan ✓     [thumb] 1. sal ✓    [thumb] skipped:  │
│                                              no measurements │
│ Wrote Skæring Have 10, 8250 Egå.sh3d: 2 floors, 41 walls, …  │
│                 [Open in Sweet Home 3D]  [Open folder]       │
└──────────────────────────────────────────────────────────────┘
```

Work runs in a background thread with progress messages ("Fetching…", "Found 3 floor plans",
"Converting 2 of 3…"). Errors (no network, Boligsiden link, no plans found, every plan failed) are shown in
the window in plain language. "Open in Sweet Home 3D" runs the Flatpak if installed, else the system's
default opener (`xdg-open`). Started with a new entry point `floorplan2sh3d-gui`.

The same flow is available without the window as `floorplan2sh3d <link>` (a link instead of a file or
folder), which writes to `plans/out/<address>/` by default; the window is a thin layer over it.

### Code layout (suggested)

- `floorplan/listing/` – `fetch.py` (HTTP, Cloudflare detection), one module per page style
  (`schemaorg.py`, `nybolig.py` for Nybolig+Estate, `danbolig.py`, `realmaeglerne.py`),
  `fallback.py`, `__init__.py` (host → reader, `Listing(address, plans)` result).
- `floorplan/merge.py` – side-by-side merge of `Plan`s.
- `floorplan/gui.py` – the window.
- `export_sh3d.py` gains labels (and per-wall height if chosen).

### Testing

- Readers: committed, hand-written HTML snippets reproducing just the markup each reader relies on (no
  real listing content). Fetching is replaced by a stub; no test uses the network.
- Optional tests against real saved pages in `tests/fixtures/pages/` (git-ignored), skipped when absent,
  like the existing reference-plan tests.
- Merge: two synthetic plans (from `tests/synth.py`) → positions, gap, unique ids, labels, and the result
  loads in Sweet Home 3D (existing Java check).
- Name cleanup: table of `og:title`/address inputs → expected names.
- GUI: a smoke test that builds the window and runs the flow with stubbed fetch/convert, skipped without
  a display. Plus a manual check on one live listing per site before calling it done.

## Calls made without the user (check these)

- Only 2D floor plans are taken where a site separates 2D and 3D plans (danbolig `floorplan2d`); 3D
  renders can't be converted. "Alternative" layouts (EDC "Se alternativ plantegning") are kept, as
  duplicates are acceptable.
- The output folder is `plans/out` under the folder the tool is started from (the project folder, per
  the README); the window shows the full path of what it wrote.
- The window does not open Sweet Home 3D by itself; it offers a button.
- Plain HTTP with a browser-like `User-Agent`; nothing beyond that to get around blocking.

## Left to the builder

Fallback C thresholds and caps; how image size parameters are requested per site; per-wall height vs
per-floor grouping; label placement details; the exact progress messages; whether readers use regex or
`html.parser` per site.
