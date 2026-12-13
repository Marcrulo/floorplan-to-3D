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

   Plans with an answer key are also scored: walls found and right, and doors, windows and texts as
   hits/total plus false finds. Mark answer keys with `.venv/bin/python tools/label_plans.py`
   (http://127.0.0.1:8765), saved to `plans/samples/labels/`; only plans marked done are scored.

   Counts going up isn't proof: open the `--debug` image of every plan that changed. Today's work turned up
   false diagonal doors and a double door read as a window only that way.
3. Fortvej's answer key, in the 1568 px wide view of the 2000×3000 `plan-1.png` (multiply by 1.28 for image
   pixels). Doors: udhus (430,515), overdækket (950,517), udhus–bryggers (1048,903), bryggers outside
   (995,1015), værelse outside (505,1066), bryggers–køkken (1088,1075), værelse–stue (557,1380), værelse 2
   (767,1338), bad (862,1400), hall–stue (812,1506), entré outside (1220,1400), entré–spisestue (1148,1515),
   spisestue outside (760,1785). Windows: (995,722), (995,962), (405,1066), (710,1066), (882,1066),
   (1220,1175), (1220,1458), (550,1722), (982,1845).

## Next steps

### 1. Measurements written with a decimal point (Mæglerhuset) — done

Both Mæglerhuset plans in the sample stop with "Could not determine scale". They write `4.00 m`: a decimal
point, and the `m` as a separate word. `METRES_RE` in `ocr.py` only takes `4,00` or `4,00m`, so no
measurement is found at all. Accept the point, and a number followed by a lone `m` word next to it. Watch that
OCR noise like `2.43` read from a height label (`H: 2.43 m`) is still taken as the height, not a length.

### 2. Several floors in one image (Mæglerhuset, Marcus Bolig, one home.dk plan) — done

Several sample plans put two or three floors side by side or one above the other, each titled
(`STUEPLAN`, `1. SAL`, `KÆLDER`, `6. Sal`, `7. Sal`). Today they become one plan, with every floor's walls in
one model. Split the image into floors (separate groups of walls with white space between them), convert each,
and merge them the way listing links already do (`floorplan.merge`), captioned with the floor's title. The
README lists "one floor per image" as a limitation, so update it.

Design (2026-12-11, after looking at the six multi-floor samples):

- **Titles.** A floor title is a floor word (`Stueplan`, `Kælder`, `Tagetage`, `1. sal` read as `1` + `sal`, `1.SAL`,
  `2. etage`, a bare `Stue`, …) that can see out of the floors. In at least one direction, rays from its start,
  middle and end leave the image without meeting a wall. Words that are also room names (`Stue`, `Kælder`, `Loft`)
  must see out on two sides. A room label can still do that, through a door on one side and a window on another.
  It then shares its piece of the image with the real title, which wins. When OCR reads only `sal`, the line left
  of it is read again on its own (EDC's `1. sal`). Fewer than two titles, or no cut found, means one floor,
  converted exactly as before.
- **Which floor a title names.** Some agents put the title above its floor (EDC, Mæglerhuset, Marcus Bolig),
  others below it (Thomas Nielsen, home.dk). One plan always uses one side. home.dk's `1. Sal` sits almost
  halfway between two stacked floors, so the side is a vote: each title leans towards the nearer wall straight
  above or below it, weighted by how much nearer. Each title's anchor is the first wall pixel on the winning side.
- **Splitting.** Cut the image recursively at the widest wall-free band (vertical or horizontal, at least 3
  wall thicknesses) that has an anchor on both sides. The cut never runs through a wall, and a detached
  shed stays with its floor (Mæglerhuset's Skur).
- **Converting.** OCR and the scale are done once for the whole image: one drawing, one scale, and
  more labels to agree. Each floor's walls, openings and rooms are found in its own crop. Its height comes from
  its own `H:` label. Wall ids get an `f<n>-` prefix.
- **Result on the sample.** All seven multi-floor images split where they should, and the eight single-floor
  plans are untouched. Still open: home-c6ab70e2's compass arrow is read as walls of the floor beside it,
  which pulls that floor's caption towards the arrow.
- **Layout.** Floors stay where the image draws them, already side by side (the user's choice for listing links),
  so the `--debug` image still lines up. Each gets its title as a label under it, as `merge` does.

### 3. Small, rotated cm labels (Marcus Bolig) — partly done

`Marcus_Bolig-7a754336` is a low-resolution image (1080×1350) with labels like `350 CM`, many rotated 90°.
OCR finds only 5 values. Try reading the image a second time rotated 90° for vertical labels (the OCR already
merges two passes), and check whether the scale-up from normalising (2.7× here) blurs the text.

Outcome (2026-12-11): partly done, and the real blocker is elsewhere.

- The labels are about 5 px tall and grey after JPEG. The cleaned OCR pass cut ink at grey 160, which broke the
  digits apart. At 200 (`TEXT_INK`) it reads 9 values instead of 1. No other sample plan got worse;
  home-c6ab70e2 moved from 127.5 to 129.0 px/m (true ≈ 133) and M?glerhuset-9840f481 gained its bathroom.
- A second pass on the image turned a quarter (vertical labels) was tried and dropped. It costs about 2 s more
  on a large image (+40 % OCR time) and only moved scales by under 1 %.
- Marcus Bolig still gets no scale, and more labels can't fix it: it draws **interior walls and windows as thin
  lines** (≈ 8 px against 17 px outer walls), so the wall mask holds only the outer wall pieces and kitchen
  appliances. Even with `--scale 57` it gives no doors, windows or rooms. The true scale is ≈ 155 px/m
  normalised (`500 CM` ≈ 787 px). Supporting this style means detecting thin-line walls, a step of its own.
  Don't do it by lowering `wall_mask`'s threshold (see the rules below).

### 4. Room labels that give both sides ("3,23 m x 4,10 m") — done

Some home.dk plans label each room once in its middle with width × depth, not along the walls.
`home-c6ab70e2` converts, but at 127.5 px/m where the labels say about 133.4 (4% small). Parse the pair
together and measure the room across and along, trying both orders. In the plans seen, the first number is
across (left–right), the second along (top–bottom). Expected: a tight group at 133.

Outcome (2026-12-11): home-c6ab70e2 now gets 133.5 px/m (was 127.5). A pair is read from one word or a run of
words on one line (`323mx410m`, `6,20mx` `2,34m`, `11,38` `m` `x` `3,82` `m`) and measured through its centre,
left–right and top–bottom. When both directions agree (stated order, else swapped), both count. Otherwise each
direction that found walls on both sides counts on its own in the stated order. That fallback matters for Thomas
Nielsen, whose room sizes mostly see out through a door top–bottom: 118.4 px/m, as before.

### 5. Wardrobe sliding door drawn slanted (Fortvej) — done

The GARD sliding door (a double arrow) is found, but its bridge runs slanted from a wall end to the far wall.
Small; look at which pair of wall ends it was built from.

Outcome (2026-12-12):

- Cause: the slanted "door" from (1092,1256) to (1046,1388) in the 1520 px normalised image took its "leaf" from
  the `2,50m` label beside it, with the arrowheads as its arc. The real opening is the straight 60 px gap between
  the free ends (1046,1328) and (1046,1388), holding only the double arrow.
- Change 1, text is never door evidence: `detect_openings(..., words)` drops ink pieces lying wholly inside a
  confident word's box (`_without_text`). Erasing whole boxes was tried first and cut real arcs running through
  labels.
- Change 2: one line along a gap in a straight wall is `single_line`, a door inside the home and a window in an
  outside wall.
- Fortvej: 13/13 doors, 9/9 windows, and the wardrobe door now straight.
- Against the first four answer keys (EDC-90256a6e, Gaarsdahl-b2bbdbe5, Mæglerhuset-14e1547f, home-36b6d44e),
  totals as found/true +false: change 2 takes windows from 17/56 +2 to 29/56 +4 (EDC and Mæglerhuset draw
  windows as one line); change 1 takes doors from 22/41 +9 to 21/41 +5. Change 1's cost is Gaarsdahl: its Bad
  door and a passage read as windows (+2 false), because the exterior flood leaks through unbridged gaps.

### 6. Light-grey door arcs (EDC), and stairs read as doors

EDC-90256a6e finds 1 of 15 doors. Two causes:

- About 4 doors: the arcs and leaves are drawn at grey ≈ 165, lighter than `INK` (160), so they never reach
  the door strokes. With `INK = 200` the four answer keys go from doors 21/41 +5 to 27/41 +14, windows from
  29/56 +6 to 35/56 +5, texts +4; all tests pass. Not taken yet because of the false doors: in EDC four are
  staircases, whose tread lines (now in the ink) fill the arc test's circle, and four are windows beside stairs
  or bathroom fittings. Mæglerhuset-14e1547f gains 4 false doors. Next: tell a stair from a door arc, then take
  the higher `INK`. Tried and dropped: requiring no ink just inside and outside the arc's circle. Strict, it
  loses a reference-plan door; loose (ink on both sides), it removes one false door, since tread lines mostly
  sit on one side.
- In progress (2026-12-12, uncommitted in `openings.py` and `tests/test_openings.py`; 144 tests pass, Fortvej
  still 13/13 doors and 9/9 windows): `INK = 200`, with dark strokes (< `DARK_INK` 160) found on their own so
  a dark arc over a grey room fill (Mæglerhuset) is not lost with the fill; and a door's swing must be clear
  (`_swing_ink` ≤ `SWING_MAX_INK` 0.08 of the quarter disc, for full arcs and, up to 20° short of the leaf, for
  leaf doors; specks shorter than half a wall dropped). The reference opening test now passes the plan's words,
  as the pipeline does (a room label sits in one swing). Four keys: doors 21/41 +5 → 26/41 +9, windows
  29/56 +6 → 36/56 +5, texts 16/51 +4 → 20/51 +2. Known loss: Gaarsdahl-bb2beaf4's Bad door (1467,1252),
  whose swing holds the unread label `222`.
- Tried and dropped: a leaf alone in a gap with glazing made a window in an outside wall. Right on Mæglerhuset
  (two windows read as leaf doors from the text beside them), but home-c6ab70e2 lost 8 real doors, because its
  exterior flood leaks into the house through missed bay windows (1. sal) and marks inner doors as exterior.
  Gaarsdahl-b2bbdbe5 leaks the same way: its kitchen window is missed because the wall block below it is
  vectorised as a diagonal, so 3 inner doors become windows. Sealing every aligned wall-end gap before the flood
  changed nothing on either plan; the leak needs a closer look first. home-c6ab70e2's 1. sal bay windows are
  missed because `window_ok` wants the walls in line with the gap, and a bay's window spans across the ends of
  two parallel side walls. Allowing that found them but left all 8 inner doors exterior (the leak has other
  ways in), and with a "level ends" check to stop slanted false windows it lost them again (the side walls are
  vectorised ~8° off), so it was dropped.
- About 9 doors: the walls beside them are thin lines (the kitchen walls, the short stubs at doorways), not in
  the wall mask, so there is no gap to look in. The same thin-line wall style as Marcus Bolig (step 3).

### 7. Thomas Nielsen's answer key (2026-12-12)

Thomas Nielsen-13da53a1 was first scored at doors 7/7 +1, windows 6/7, texts 4/9 +2.

- Done (`969c44f`): the false door was a slanted "gap" from the Bryggers door's jamb (a short wall's free end) to
  the far end of the Bad wall beside the door's swing, holding the Bryggers door's own arc turned 14°. A gap
  must now lie ahead of or beside each free end (`BEHIND_COS`). Also removed false slanted doors on EDC-90256a6e,
  John Frandsen-7497b219 and Mæglerhuset-9840f481. Doors 7/7.
- Done (`e0a4c28`): the room "ers/Bryggers". The cleaned OCR pass read "B" and "ers" inside the raw pass's
  "Bryggers", and the passes were merged by IoU only. A reading mostly inside another is now the same text, and a
  fairly sure whole word (conf ≥ 60) beats its pieces, however sure (home.dk's "4" at 92 inside "4,66m" at 73).
  Texts 5/9 +1.
- Still open there: `Køkken` is written vertically and not read; `Stue` and `Spisestue` are one room in the
  output (a glass partition with no wall), while the key names them apart; the terrace is closed on one side
  by a thin line only, so it is no room and its window (1733,1904) is missed.

### 8. Rooms that leak to the outside (Gaarsdahl, home.dk)

Most missed texts on the keys are room names that OCR reads but that land in no room, because the room's
free space reaches the image border through an exterior opening that was never bridged. home-36b6d44e:
`ENTRÉ`, `STUE`, `KØKKEN`, `ALTAN` all outside; Gaarsdahl-b2bbdbe5: `Køkken`, `Entré`, `Bad`.

Done (`0a16279`): a square block of wall at a corner (home-36b6d44e's pillars beside the Stue's windows,
Gaarsdahl's block under the kitchen window) skeletonised to a fat diagonal (68-81 px across, walls 19). A
diagonal at least 2 wall thicknesses across, whose triangle with an L through its corner is solid wall, now
becomes that L. It needed the two changes below first, or it cost more than it gained. home-36b6d44e's rooms
now close, though Stue, Entré and Køkken are one room: the Stue-hall door is not found, and its left gap (a
door, then a window) is read as one window.

### 9. Window and name fixes (2026-12-12, second round)

Totals over the seven keys, as found/true +false, from the start of this round to its end: doors 43/61 +9 ->
44/61 +11, windows 51/78 +6 -> 62/78 +4, texts 32/79 +7 -> 37/79 +7.

- `035cb44`: a room name of several words is one name ("Teknik Rum"; EDC's "Værelse med" over "lille køkken").
  `ned`, `OVN`, `OPV` are no names (`b255f4c`).
- `68f4cd6`: a window's gap is split at thin piers (solid across the whole wall band, too thin for the wall
  mask), each piece classified on its own: two windows, or a balcony door beside a window (home-c6ab70e2,
  John Frandsen, Thomas Nielsen-def1b6b4).
- `9f51edc`: `_glazing` sampled across the wall in whole-pixel steps from a half pixel, and round half to even
  skipped a 1 px line on the centre line. Mæglerhuset-14e1547f windows 8/16 -> 13/16. Rounding half up in
  `_inside` instead changed no sample plan, so it was left.
- `5d8a071`: glazing is looked for across the thickness of the gap's own wall (thick outer walls with a frame
  line on each face).
- `27d14ba`: door-leaf evidence only for gaps of at most 1.2 m.

Still open from this round:

- Thomas Nielsen-def1b6b4's Stue floor: its top wall (front door and two windows) has free-standing piers
  about 1.5 wall thicknesses square, which `wall_mask` drops as compact blobs (< 3 t), so there is no wall to
  find openings in. Two windows whose frames touch with no pier (2. sal, bottom) stay one window. A narrow
  window (0.29 m) beside a pier: allowing pieces down to 0.2 m read it as a door, so it was dropped.
- home-36b6d44e: a kitchen counter line is a false double door; the Entré corner's door is missed.
- EDC-90256a6e: false doors in its staircases (now 5).

### Square walls (2026-12-13, after Elmehusene 117 looked jagged)

Walls are almost always at 0 or 90 degrees, so `SNAP_DEG` is now 12 (was 3). A snapped line sits at the median
of its walls' skeleton pixels, not of their end nodes: a block of wall at a corner pulls a skeleton's end aside
(EDC's Fyrrum wall moved 8 px and its door's arc no longer fitted). A gap within 12 degrees of an axis whose one
end is a free wall end across it has that end slid along its wall onto the gap's line before it is measured
(`_squared` in openings.py; Mæglerhuset-9840's terrace door hugged a jamb stub otherwise).

Keyed changes against the previous commit: EDC-90256a6e walls 87/98% → 88/99%, false doors 5 → 4;
Thomas Nielsen-def1b6b4 walls right 99 → 100%, false doors 1 → 0; Gaarsdahl-b2bbdbe5 doors 2/4 → 4/4 (+1 false),
false windows 3 → 1, walls 96/99% → 94/98%; Mæglerhuset-14e1547f windows 15/16 → 14/16 +1; home-36b6d44e
false doors 1 → 2, walls right 94 → 92%.

Still open from this round:

- Classification flips on a 1 px shift of a wall line: Mæglerhuset-14e1547f's Værelse window (bottom) now has
  door-leaf evidence (probably its "2.66 m" label), and home-36b6d44e gains a door slanting 13 degrees across
  its corridor. Letting glazing outrank leaf-only evidence fixed the first but turned most of
  John_Frandsen-1385f45c's and home-c6ab70e2's doors into windows; refusing unsquarable near-axis gaps lost
  real doors on both Mæglerhuset plans.
- Elmehusene 117 Stueplan: the door beside Stue's right window (with a side light) is one window; the front
  door and the 1.8 m window in the Entré's left wall are missed.

## Answer keys

`tools/label_plans.py` serves a page at http://127.0.0.1:8765 for marking a sample plan's walls (centre lines,
drawn through openings), doors and windows (the clear gap between wall faces), and texts (room names and floor
titles only, not measurements or small marks such as `op`, `ned`, `OPV`). Labels go to `plans/samples/labels/`.
`tools/sample_plans.py run` scores every plan whose key is marked done. Keys so far: EDC-90256a6e,
EDC-ecd993ec, Ejendomsmæglerfirmaet_Thomas_Nielsen-13da53a1, Ejendomsmæglerfirmaet_Thomas_Nielsen-def1b6b4,
Gaarsdahl-b2bbdbe5, Mæglerhuset-14e1547f,
home-36b6d44e.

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
