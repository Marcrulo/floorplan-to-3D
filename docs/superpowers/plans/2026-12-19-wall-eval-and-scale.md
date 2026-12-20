# Wall evaluation, the scale problem, and what next (2026-12-19)

What a week of measuring found, and the plan it changed. The short version: walls are the strong part of the
converter; **scale is what stops plans converting**, and its causes are now known; doors, windows and rooms
can't be judged until answer keys exist again.

## Where it stands

- Branch `wall-detection-improvements`, **not committed**:
  - `tools/wall_eval.py`: wall-only evaluation (no scale, no OCR), so plans whose scale fails are measured too.
  - `src/floorplan/walls.py`: `_close_tjunctions`, a wall end that stops short of another wall (by less than
    1.2 wall thicknesses, far less than any door) is pulled onto it.
  - `.gitignore`: `experiments/`.
- Tests: 149 passed, 9 skipped, 1 failed: `test_listing_images::test_save_svg_renders_white_background` needs
  `gi` (PyGObject), which the README gets from system site-packages. Unrelated to this work.
- `plans/samples/` and its answer keys (`plans/samples/labels/`) are **not on this machine**: the 7 keys the
  2026-12-11 scorecard used are lost and must be made again.
- Test set used here: six real listings in `experiments/` (local only, the images belong to their owners),
  one plan each from EDC, Thomas Nielsen, Gaarsdahl, John Frandsen, Mæglerhuset and Marcus Bolig. Full
  pipeline: 4 convert, Mæglerhuset and Marcus Bolig stop with `ScaleError`.

## What was measured

`tools/wall_eval.py` scores the detected walls against the plan's own line ink (dark strokes, skeletonised, long
components): *ink-recall* (share of ink near a detected wall) and *precision* (share of detected wall on ink).
The ink includes furniture, stairs, dimension lines and text, so recall can't reach 100 %; compare versions,
not absolute values. A `<image>.wall.json` answer key, if present, is scored too.

| plan | walls | ink-recall | precision |
|---|---|---|---|
| EDC | 27 | 29 % | 100 % |
| Thomas Nielsen | 58 | 48 % | 100 % |
| Gaarsdahl | 21 | 57 % | 100 % |
| John Frandsen | 16 | 64 % | 100 % |
| Mæglerhuset | 12 | 37 % | 100 % |
| Marcus Bolig | 59 | 41 % | 100 % |

Identical under OpenCV 4.11/numpy 1.26 and OpenCV 5.1/numpy 2.5. The debug images (`--debug`) show the
missed ink is almost all non-wall: stair treads, furniture, dimension lines, glazing, text.

What that settled about the 2026-12-11 wall ideas:

- **Thin-line wall channel: rejected.** Prototyped three ways (thin ink the opening removes; plus parallel-pair
  bridging; plus "long, straight, wall at both ends, not continuing the wall's line"). On every version the
  only thing it reliably adds is **window glazing**, which runs straight between two wall ends exactly like a
  thin wall, and slips the collinearity test at corners. Making windows into walls would cost windows and
  rooms for almost no wall gain. "Marcus Bolig gets nothing" was a scale failure, not a wall one: its walls are
  found (59).
- **Two-mode wall thickness: not needed.** `t` equals the median per-wall thickness on all six (19 px after
  normalising; Marcus Bolig 17), and per-wall thickness is already measured where it matters (`_thickness`).
- **Closing T-junctions: rarely needed.** Five of six plans have no wall end that stops short of another wall;
  Marcus Bolig has a few. Done anyway (above): it can't wall off a door, and it stops rooms leaking.

## Scale is the blocker

Both failures were traced label by label (`estimate_scale`: a label casts rays to the nearest walls, span ÷
value is a candidate, candidates must give walls 0.10-0.60 m thick, and two must agree within 5 %).

- **OCR never reads rotated labels.** `read_words` reads the upright image only. Mæglerhuset writes 4.74 m,
  2.04 m, 2.00 m, 1.07 m, 0.91 m vertically; Marcus Bolig 347, 288, 380, 615, 216, 577, 625 CM. All missing.
  OCR of a 90°-turned copy reads them (4 and 9 labels).
- **Rays measure the wrong span.** They leak through windows and doors and through walls drawn in a light
  colour (Mæglerhuset's bedroom-entrance wall is pale grey, not in the wall mask), or measure across a room
  when the label belongs to a wall. Marcus Bolig dimensions along **dimension lines with end ticks**, often
  over part of a wall or along a terrace outline, which wall rays can't measure at all.
- **More labels alone make it worse.** Adding the rotated labels, Mæglerhuset returns **124 px/m, true ≈ 64**
  (normalised px): a house half its size, with no error. Refusing is better than that. A door leaf is an
  independent check: Mæglerhuset's living-room door is 0.84 m at the true scale and 0.44 m at 124.
- Measured by hand (original image pixels, what `--scale` takes): **Mæglerhuset ≈ 222 px/m** (the 4.95 m wall
  is 1098 px), **Marcus Bolig ≈ 55 px/m** (54-58 from three dimensions; rough, check it). With
  `--scale 222`, Mæglerhuset converts: 15 walls, 2 doors, 1 window, but **0 rooms** although its room names are
  read, and height 2.50 m (default) although it says `H: 2.76 m`.

## ML: looked at, parked

CPU inference is fine: three projects ship weights that run on a CPU in under ~2 s a plan
([torch-floorplans](https://github.com/panedrone/torch-floorplans), Mask R-CNN, synthetic training, MIT;
[FloorPlanNet](https://github.com/thatguywhodoestecheverysatnight/FloorPlanNet), 4 MB INT8 ONNX, synthetic
training, MIT, half-finished; [floorplan-studio](https://github.com/ajayfjfj/floorplan-studio), SegFormer-B0 on
CubiCasa5K, the only one with real-plan numbers, CC BY-NC). None reads scale, and all are weaker at walls
than this converter (floorplan-studio: wall instance F1 7.5 %). Where one could help is doors and windows, as
a second opinion, and that can only be judged with answer keys. All are single-author, new, with 0-2 stars:
run only their `.onnx` file through our own onnxruntime wrapper, not their code.

## Next steps, most useful first

1. **Make the branch committable.** A unit test for `_close_tjunctions` in `tests/test_walls.py` (a stem
   stopping 0.5 t short of a crossbar is pulled onto it; one stopping a door's width short is not). Then
   commit.
2. **Make scale measurable.** A scale truth per plan, measured by hand like above, and a scale check next to
   `wall_eval.py`: estimated vs true per plan, counting *refused* and *wrong by more than 3 %* separately.
   Wrong is the worse outcome. Verify the four that convert today (EDC 121, Thomas Nielsen 118, Gaarsdahl 77,
   John Frandsen 77 normalised px/m) are right before trusting them as a baseline.
   *Done 2026-12-20:* `tools/scale_eval.py` reads a hand-measured `plan.scale.json` beside each plan. All four
   are within 0.4 % of truth (EDC 103.5, Thomas Nielsen 168.8, Gaarsdahl 158.6, John Frandsen 361 original
   px/m); Mæglerhuset (222) and Marcus Bolig (55) refuse. Marcus Bolig's drawing contradicts itself (50-60 px/m
   by dimension), so its truth carries a 10 % tolerance. English OCR (`--lang eng`, `ocr.LANG`) was tried:
   it reads no more measurement labels than Danish (fewer on Thomas Nielsen and Mæglerhuset) and changes no
   outcome, so Danish stays the default; the setting remains for English-language plans.
3. **Read rotated labels.** OCR a 90°-turned copy (only for measurement-like words), turn the boxes back, and
   let a vertical label measure vertically.
4. **Measure the span a label belongs to.** Follow the wall the label sits beside to its ends (corner, wall
   end), or the dimension line with ticks it sits on, instead of free rays.
5. **Check before answering.** Test the winning scale against door leaves (0.7-1.0 m) and wall thickness;
   if no group passes, refuse. Optional fallback when no labels work: scale from door leaves, marked as
   approximate in the output and the CLI's message, instead of producing nothing.
   *Done when:* Mæglerhuset and Marcus Bolig get scales within 3 % of truth, the other four don't change, and
   no plan gets a wrong scale.
   *Steps 3-5 done 2026-12-20:* `tools/scale_eval.py`: 5 ok (all within 1 %), Marcus Bolig refused, none wrong.
   - Rotated labels: `read_words` also reads quarter-turned copies of the plain and the cleaned image (the
     cleaned one alone loses most vertical text), keeps only measurements, joins room sizes while upright,
     and marks them `vertical`. Mæglerhuset gains 4.74, 2.04, 2.00, 1.07; Marcus Bolig 9 labels. OCR time
     roughly doubles (test suite 31 s -> 53 s).
   - Spans: the real fault was the obstacle map, not ray direction. Mæglerhuset's interior walls are ~5 px,
     too thin for the wall mask, so rays ran through them. `scale.span_stops` adds solid dark strokes at
     least 0.2 t wide and 1.5 t long (thin walls; not hairlines, door leaves or text). A vertical label
     measures vertically. Following the wall to its corner was not needed.
   - Checks: `openings.door_leaves` finds door leaves without a scale (clear quarter arcs at free wall ends);
     with two or more, a scale that makes their median leaf outside 0.6-1.1 m is vetoed and the next group
     is tried. Two equally supported groups more than 10 % apart: refuse. Honest limits: the door finder
     only sees plain arc doors (EDC 3, Thomas Nielsen 2, the others 0; a broader search found false 0.45 m
     "doors" on Gaarsdahl and was dropped), so on Mæglerhuset the correct spans, not the checks, are what
     prevent the old 1.9x answer. Marcus Bolig: its own dimensions disagree by up to 20 % and only 2 of 20
     labels land near the truth, so refusing is right; `--scale 55` remains the way.
   - Not done: the door-leaf fallback scale for plans with no usable labels.

6. **Mæglerhuset's rooms and height.** With its scale fixed: why no rooms (light-grey walls not in the mask?
   leaks through the doors?), and why `H: 2.76 m` isn't read.
   *Done 2026-12-20.* Rooms: Mæglerhuset had none because its interior walls are too thin for the wall mask
   (no walls, so no doors in them) and its front door wasn't detected, so the whole flat reached the outside.
   `detect_rooms` now also closes rooms (rooms only; the plan's walls and openings are unchanged) with the
   thin strokes of `scale.span_stops`, the openings found among them, and `doorway_closers`: a wall's line
   carried across a gap of at most 1.2 m ahead of a free end or corner, never through a room name, from
   walls at least 1.5 t long (Thomas Nielsen's arrowheads at wall faces are not walls). Rooms per plan,
   before -> after: EDC 1 -> 3, Thomas Nielsen 5 -> 6 (Repos/Værelse no longer merged), Gaarsdahl 3 -> 4,
   John Frandsen 5 -> 5, Mæglerhuset 0 -> 5 (Entrè still open: its door is drawn as a leaf at 90° in a gap
   between two corners), Marcus Bolig 0 -> 0. Rejected on the way: using the thin-stroke map as the wall
   mask everywhere (Marcus Bolig 63 -> 239 walls) and re-running opening detection on it alone (lost John
   Frandsen's window and a room). Still open: Mæglerhuset's thin interior walls are not walls in the 3D model.
   Height: "H: 2.76 m" was read as "278m" with the "H:" lost; a measurement with unread ink just left of it
   is read again from further left, kept only if it reads as a height. Gaarsdahl's "H:285" was swallowed
   into a two-line "Stue" word; with no height found, the block under each room name is read again (2-4 m
   only). Mæglerhuset 2.76 m, Gaarsdahl 2.85 m (were 2.50 default).

7. **Answer keys again.** `tools/sample_plans.py fetch` (same seed, the homes still for sale) or the six in
   `experiments/`, marked in `tools/label_plans.py`. Needed before any door/window/room work can be judged.
   *Done 2026-12-20:* `tools/key_eval.py` scores doors, windows and rooms against a `plan.key.json` beside
   each of the six plans (local, like the images: opening ends and a point per named indoor room, original
   pixels). Each plan runs at its true scale, so scale misses don't hide the later stages. The keys were
   marked by Claude by eye on a pixel grid, starting from the detector's output; a person should look them
   over (Marcus Bolig is the least certain). Baseline (`experiments/_work/key_eval_baseline.json`):

   | plan | doors | windows | rooms (named right) |
   |---|---|---|---|
   | EDC | 3/4 | 3/5 | 3/5 (3) |
   | Thomas Nielsen | 8/10 | 6/8 | 6/11 (6) |
   | Gaarsdahl | 4/4 +1 | 2/3 +1 | 4/5 (3) |
   | John Frandsen | 4/5 +1 | 2/2 | 5/5 (5) |
   | Mæglerhuset | 1/6 +1 | 1/2 | 5/6 (5) |
   | Marcus Bolig | 1/8 +2 | 1/4 | 0/8 (0) |
   | **all** | **21/37 +5** | **15/24 +1** | **23/40 (22)** |

   What the misses are: Mæglerhuset's five doors sit in thin walls (only rooms see those, step 6) and its
   kitchen window is read as a door; EDC's glazed double-line corner (2 windows) and Altan door; Thomas
   Nielsen's front door, a 1. Sal bedroom door and two small ground-floor windows; false finds are open
   passages read as doors or windows (Gaarsdahl, John Frandsen). Rooms lost are mostly merges through
   passages and Thomas Nielsen's ground floor (Entré and Køkken Alrum).
8. **Doors and windows.** EDC's outer wall drawn as grey double lines and read as windows (its rooms leak out
   through it), EDC's light-grey door arcs. Classical first, on the answer keys.
9. **ML second opinion for doors and windows** (only after 7): one ONNX model, our own wrapper, scored on the
   same keys as the classical detector.

## Rules learned

- Measure first. The wall plan of 2026-12-11 was ranked from impressions; measured, two of its three
  steps had nothing to fix, and one would have broken windows.
- A wrong scale is worse than no scale: the user can supply `--scale`, but can't see that a model is half size.
- Glazing looks like a thin wall to every geometric test. Telling them apart needs the opening's context
  (what the door/window detector knows), not the wall mask.
