# Next steps after home.dk support (2026-12-11)

Where the converter stands, how to check a detection change, and what to do next, most useful first.
Nothing here is designed yet: each step starts with a look at the plans named, then a short design.

## Where it stands

- `62a9ecd`: plans drawn in a strong colour (home.dk's red walls) are read; scales that would make walls
  thinner than 10 cm or thicker than 60 cm are ignored.
- `b74dc4b`: home.dk's drawing style. Doors drawn as a half-open leaf with a short arc, windows as a grey band
  (up to 3.6 m wide), a door right beside a window in one gap, gaps that end at the side of another wall,
  glazing found in an inner wall made a door. Thin lines no longer fade when an image is shrunk. Scale is the
  largest agreeing group of candidates, not the median.
- Neither commit is pushed. 122 tests pass.
- Fortvej 42, 2610 Rødovre (home.dk, `plans/out/Fortvej 42, 2610 Rødovre/plan-1.png`): 13/13 doors, 9/9
  windows, 9 named rooms. The one extra door is the wardrobe's sliding door, a real opening.

## How to check a detection change

1. `.venv/bin/pytest` (the 8 reference tests need `tests/fixtures/edc_stueplan.png`, see README).
2. The sample of real plans: 15 homes from 8 agent chains, taken from FindDatBolig's database.

   ```
   .venv/bin/python tools/sample_plans.py fetch                       # once; to plans/samples/
   .venv/bin/python tools/sample_plans.py run --save before.json      # before the change
   .venv/bin/python tools/sample_plans.py run --compare before.json   # after: rows that changed say "was: …"
   ```

   Counts going up isn't proof: open the `--debug` image of every plan that changed. Today's work turned up
   false diagonal doors and a double door read as a window only that way.
3. Fortvej's answer key, in the 1568 px wide view of the 2000×3000 `plan-1.png` (multiply by 1.28 for image
   pixels). Doors: udhus (430,515), overdækket (950,517), udhus–bryggers (1048,903), bryggers outside
   (995,1015), værelse outside (505,1066), bryggers–køkken (1088,1075), værelse–stue (557,1380), værelse 2
   (767,1338), bad (862,1400), hall–stue (812,1506), entré outside (1220,1400), entré–spisestue (1148,1515),
   spisestue outside (760,1785). Windows: (995,722), (995,962), (405,1066), (710,1066), (882,1066),
   (1220,1175), (1220,1458), (550,1722), (982,1845).

## Next steps

### 1. Measurements written with a decimal point (Mæglerhuset)

Both Mæglerhuset plans in the sample stop with "Could not determine scale". They write `4.00 m`: a decimal
point, and the `m` as a separate word. `METRES_RE` in `ocr.py` only takes `4,00` or `4,00m`, so no
measurement is found at all. Accept the point, and a number followed by a lone `m` word next to it. Watch that
OCR noise like `2.43` read from a height label (`H: 2.43 m`) is still taken as the height, not a length.

### 2. Several floors in one image (Mæglerhuset, Marcus Bolig, one home.dk plan)

Several sample plans put two or three floors side by side or one above the other, each titled
(`STUEPLAN`, `1. SAL`, `KÆLDER`, `6. Sal`, `7. Sal`). Today they become one plan, with every floor's walls in
one model. Split the image into floors (separate groups of walls with white space between them), convert each,
and merge them the way listing links already do (`floorplan.merge`), captioned with the floor's title. The
README lists "one floor per image" as a limitation, so update it.

### 3. Small, rotated cm labels (Marcus Bolig)

`Marcus_Bolig-7a754336` is a low-resolution image (1080×1350) with labels like `350 CM`, many rotated 90°.
OCR finds only 5 values. Try reading the image a second time rotated 90° for vertical labels (the OCR already
merges two passes), and check whether the scale-up from normalising (2.7× here) blurs the text.

### 4. Room labels that give both sides ("3,23 m x 4,10 m")

Some home.dk plans label each room once in its middle with width × depth, not along the walls.
`home-c6ab70e2` converts, but at 127.5 px/m where the labels say about 133.4 (4% small). Parse the pair
together and measure the room across and along, trying both orders. In the plans seen, the first number is
across (left–right), the second along (top–bottom). Expected: a tight group at 133.

### 5. Wardrobe sliding door drawn slanted (Fortvej)

The GARD sliding door (a double arrow) is found, but its bridge runs slanted from a wall end to the far wall.
Small; look at which pair of wall ends it was built from.

## Rules learned the hard way

- Don't lower `wall_mask`'s thinness threshold (0.4 × wall thickness): home.dk's door leaves are about that
  thick and would become walls.
- Check door arcs before window glazing. The other order turns double doors with threshold lines into windows.
  Fittings beside a window no longer pass as door arcs, because filled shapes are removed from the door
  strokes.
- Every leaf-door relaxation needs the "along or across a wall" rule, or doors appear diagonally across rooms.
  Quarter-circle doors must stay free of it: the reference plan's bathroom door is slanted.
- Count glazing only strictly inside the wall: kitchen counters often touch the wall's face.

## Dropped: Boligsiden links

Dropped at the user's request. If it comes back: scripts get Cloudflare's check on every boligsiden.dk page,
including the `/viderestilling/<id>` agent links, and `robots.txt` disallows those. The open search API
(`api.boligsiden.dk/search/cases`, which FindDatBolig uses) finds a home by `zipCodes` + `roads`, and its record
holds `caseUrlFloorPlan`, the agent's original plan. There is no filter by ID, so an ID-only link needs the
address from FindDatBolig's database first.
