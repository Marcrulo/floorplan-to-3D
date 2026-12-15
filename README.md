# floorplan2sh3d

Turns a floor plan image from a Danish property listing (EDC, home, Boligsiden, …) into a
[Sweet Home 3D](https://www.sweethome3d.com) home, with walls, doors, windows and named rooms at
real-world size, so you can view it in 3D and edit it.

```
floorplan2sh3d stueplan.png            # writes stueplan.sh3d and stueplan.json next to the image
floorplan2sh3d stueplan.png -o out/hus.sh3d --debug
```

### From a listing link

```
.venv/bin/floorplan2sh3d-gui
```

opens a page in your browser (served from this machine only, at http://127.0.0.1:8766; `--port`, `--out` and
`--no-browser` change that): paste the link to a home on EDC, home, Nybolig, danbolig, Estate, RealMæglerne or
LokalBolig and press *Convert*. Each floor is shown with what was detected on it; the result can be opened in
Sweet Home 3D, its folder opened, or the `.sh3d` downloaded. Reloading the page shows the last conversion again. The tool finds every floor plan on the page and puts them next to each other,
each with its name underneath, in one file named after the address:

```
plans/out/Skæring Have 10, 8250 Egå/
    Skæring Have 10, 8250 Egå.sh3d      open this in Sweet Home 3D
    Skæring Have 10, 8250 Egå.json
    plan-1.png, plan-1-debug.png, …     the downloaded plans and what was detected on them
```

Converting the same home again replaces its folder. Links to other estate agents' sites are tried too: the tool
then looks through all the pictures on the page for ones that look like floor plans.

Boligsiden and Boliga don't allow automatic downloads. A link from them that leads on to the estate agent's
page is followed, and the window says which page it used; otherwise open the listing there, click through to
the agent, and paste that link.

Without the window: `.venv/bin/floorplan2sh3d <link>` does the same and prints what it found.

### Converting a folder of plans

Put your floor plan images (PNG or JPEG) in the `plans/` folder and run

```
.venv/bin/floorplan2sh3d plans/ --debug
```

Each image `plans/<name>.png` gets its own folder: `plans/out/<name>/` with `<name>.sh3d`, `<name>.json`
and `<name>-debug.png`.
Any folder works the same way, and `-o` picks another output folder. If one image fails, the others are
still converted. The images and results in `plans/` are not committed.

Open the `.sh3d` file in Sweet Home 3D. Sweet Home 3D shows sizes in feet by default; switch to
centimetres under *Preferences → Unit*.

## What it reads from the image

- **Walls:** the thick black lines, including slanted ones, each with its own thickness. Plans drawn in a
  strong colour, such as home.dk's red walls, work too.
- **Doors:** quarter-circle swings, or a door leaf drawn half open with a short arc (home.dk). Single and
  double doors are detected, and a door in an outside wall becomes a front door.
- **Windows:** thin parallel lines or a grey band inside an outside wall, also when a door sits right beside
  the window with no wall between them.
- **Scale:** worked out from the measurements on the plan (`7,79`, `4.00 m`, `754`, `230 CM`). If they can't
  be read, the tool stops and asks for `--scale`.
- **Wall height:** taken from an `H : 2,30` label, else 2.50 m.
- **Several floors in one image:** when the floors are titled (`Stueplan`, `1. sal`, `Kælder`, …) and drawn
  with white space between them, each floor is converted on its own. It keeps its place in the image,
  gets its own wall height from its own `H :` label, and has its title written under it.
- **Rooms:** the enclosed areas that contain a room name. Open-plan spaces get combined names such as
  `Køkken/Stue`.

## Options

| Option | Meaning |
|---|---|
| `-o, --output FILE` | Output `.sh3d`. A `.json` with the same name is written alongside it. For a folder: the output folder, one subfolder per image (default `<folder>/out`). |
| `--scale PX_PER_M` | Pixels per metre in the image. Use this when the plan has no readable measurements. |
| `--height M` | Wall height in metres. Overrides the plan's `H :` label. |
| `--debug` | Also writes `<output>-debug.png`, showing what was detected on top of the image. |

The `.json` file holds the detected plan in metres (walls, openings, rooms). Other exporters can
build on it.

## Limitations

- Works best on the common Danish listing styles: solid black or red walls and the usual door and window
  symbols.
- Several floors in one image are told apart only by their titles; untitled floors become one plan.
- Stairs, the terrace, kitchen and bathroom fittings, and furniture are not converted.
- Door swing direction is not detected.
- Rooms without a readable name label are left out.

Check the `--debug` image, then fix anything that was missed in Sweet Home 3D.

## Setup (Ubuntu)

```
sudo apt install tesseract-ocr tesseract-ocr-dan python3-venv
pip install --user opencv-python                 # or: sudo apt install python3-opencv
python3 -m venv --system-site-packages .venv     # the venv reuses that OpenCV
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest                                 # optional: run the tests
```

Eight tests compare against a real listing plan. That image isn't in the repository, because it belongs to
the listing's owner. Put a copy of the plan used during development (or your own, adjusting the expected
values) at `tests/fixtures/edc_stueplan.png` to run them; otherwise they are skipped.

Sweet Home 3D: `flatpak install flathub com.sweethome3d.Sweethome3d`. One test also loads the
generated files with Sweet Home 3D's own reader (via `java`); it is skipped if the Flatpak isn't installed.

The door and window models in `src/floorplan/assets/` come from Sweet Home 3D's default catalogue
(GNU GPL / CC-BY); see `src/floorplan/assets/LICENSE.txt`.
