# floorplan2sh3d

Turns a floor plan image from a Danish property listing (EDC, home, Boligsiden, …) into a
[Sweet Home 3D](https://www.sweethome3d.com) home, with walls, doors, windows and named rooms at
real-world size, so you can view it in 3D and edit it.

```
floorplan2sh3d stueplan.png            # writes stueplan.sh3d and stueplan.json next to the image
floorplan2sh3d stueplan.png -o out/hus.sh3d --debug
```

Open the `.sh3d` file in Sweet Home 3D. Sweet Home 3D shows sizes in feet by default; switch to
centimetres under *Preferences → Unit*.

## What it reads from the image

- **Walls:** the thick black lines, including slanted ones, each with its own thickness.
- **Doors:** quarter-circle swings. Single and double doors are detected, and a door in an outside wall
  becomes a front door.
- **Windows:** thin parallel lines inside a wall.
- **Scale:** worked out from the metre labels on the plan (e.g. `7,79`). If they can't be read, the tool
  stops and asks for `--scale`.
- **Wall height:** taken from an `H : 2,30` label, else 2.50 m.
- **Rooms:** the enclosed areas that contain a room name. Open-plan spaces get combined names such as
  `Køkken/Stue`.

## Options

| Option | Meaning |
|---|---|
| `-o, --output FILE` | Output `.sh3d`. A `.json` with the same name is written alongside it. |
| `--scale PX_PER_M` | Pixels per metre in the image. Use this when the plan has no readable measurements. |
| `--height M` | Wall height in metres. Overrides the plan's `H :` label. |
| `--debug` | Also writes `<output>-debug.png`, showing what was detected on top of the image. |

The `.json` file holds the detected plan in metres (walls, openings, rooms). Other exporters can
build on it.

## Limitations

- Works best on the common Danish listing style: solid black walls and standard door and window symbols.
- Handles one floor per image. Stairs, the terrace, kitchen and bathroom fittings, and furniture are not converted.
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
