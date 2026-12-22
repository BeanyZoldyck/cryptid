# Multiscale tiling on missing face anchors

The L4 experiment runs the same DSFD checkpoint over two grids of
overlapping crops: 67% of frame width and height on a 2×2 grid and 42%
on a 3×3 grid. Crops are enlarged by the inverse fraction at inference.
Detections are mapped back to the native frame; boxes clipped by an
internal crop seam are discarded, while boxes at the actual frame edge
are kept. The cross-tile IoU threshold is 0.35. A distinct tile proposal
above the existing DSFD 0.25 cutoff can become an anchor. This is a
benchmark experiment, not an approval or export path.

## Evaluation sets

- **172 documented missing-anchor frames:** eight from `peek_03` and
  164 from the eight moving-slit clips after the boundary fallback.
  Annotation-based selection is a diagnostic, not a method for deciding
  which frames to tile in unseen footage. Tiling also runs on the two
  adjacent frames on either side to allow the new detections to anchor
  propagation. The comparison retains the masks from the previous
  pipeline so coverage cannot decline through replacement.
- **Fresh holdouts:** OTB `Trellis` and `Freeman1`. The tiles run on every
  frame without using annotations to select frames or regions. OTB
  annotates a single target rectangle; outside-target area includes other
  faces and is not a false-positive rate.

The tests separate direct tile masks, a rerun of optical flow and both
propagation stages with the new anchors, and a constrained alternative
that requires an overlapping detection on an adjacent frame and limits
optical flow to three frames.

## Results

The stress run processed all **172** selected frames and **63** context
frames. Ninety-seven of those 235 frames produced a tiled score above
0.25 somewhere in the image; a score does not imply a target detection.

| Original missing-anchor cohort | Fully covered / 172 | Zero coverage | Outside-face area |
|---|---:|---:|---:|
| Before tiling | 0 | 172 | 3.01% |
| Direct tile masks | 8 | 132 | 8.84% |
| Tiles with propagation rerun | 44 | 59 | 29.88% |
| Confirmed tiles with three-frame flow | 7 | 117 | 11.33% |

Across **all 1,442 scored stress frames**, the propagation rerun raised
complete coverage from 1,117 to 1,175 frames and reduced zero coverage
from 184 to 71. Outside-face area rose from 20.94% to 26.41%.
Confirmation and short flow recovered 37 fewer complete frames than
the full rerun in the missing-anchor cohort, with lower spill.

| Holdout | Method | Fully covered | Zero coverage | Outside target |
|---|---|---:|---:|---:|
| Trellis | Before tiling | 569/569 | 0 | 7.26% |
| Trellis | Direct tiles | 569/569 | 0 | 7.68% |
| Trellis | Tiles with propagation rerun | 569/569 | 0 | 13.52% |
| Trellis | Confirmed tiles with three-frame flow | 569/569 | 0 | 7.48% |
| Freeman1 | Before tiling | 325/326 | 0 | 3.03% |
| Freeman1 | Direct tiles | 325/326 | 0 | 4.14% |
| Freeman1 | Tiles with propagation rerun | 325/326 | 0 | 11.84% |
| Freeman1 | Confirmed tiles with three-frame flow | 325/326 | 0 | 3.63% |

The constrained variant was added after seeing Trellis's spill; Freeman1
was evaluated after fixing that rule. Neither real holdout gained a
fully covered frame. Their combined outside-target area increased from
5.60% to 12.86% with the full rerun, or to 5.97% with confirmed flow.
These runs do not support turning on all-frame tiling and propagation
by default.

## Examples and release verification

- `peek_03` frame 21 (zero-based) had zero coverage before tiling.
  Neighboring tile anchors plus propagation covered all **5,430** visible
  target pixels; direct tiles alone still covered none.
- `slit_02` frame 75 gained coverage, but the full rerun still exposed
  **2,073 of 9,360** visible target pixels. At frame 6 of the same clip it
  added **166,311** mask pixels outside the target rectangle after
  accounting for the baseline, for only 1,120 newly covered target
  pixels. That outside-target count can include other faces.
- `Trellis` frame 317 was already completely masked for the annotated
  face. The full rerun added **16,256** pixels outside that target,
  without a coverage gain.

To check the normal release path, tiled DSFD detections were merged into
a copy of the DSFD input for `peek_03`. The standard proposal command
covered the frame-21 annotation and produced 90 unapproved entries.
Export rejected frame 0 and produced no MP4. All 24 tests passed,
including source-coordinate remapping, seam handling, cross-scale
deduplication, adjacent-frame confirmation and the review gate.

## Reproduction

1. Generate the audited frame plan by adding
   `--missing-anchor-frames missing.json` to the stress comparison with
   pose, registration and boundary extension enabled.
2. Run `scripts/compare_partial_detectors.py dsfd` with the saved DSFD
   model, `--tiled --stride 1 --include-slit --frames missing.json
   --frame-context 2` on the stress clips.
3. Build `Trellis` and `Freeman1` from the
   [OTB mirror](https://rvlab.snu.ac.kr/research/tracker_benchmark), run
   baseline inference, and run DSFD with `--tiled --stride 1` without
   frame selection.
4. Pass the tile JSONL using `--tiles` on
   `scripts/score_redaction_coverage.py` alongside the existing DSFD,
   head and pose inputs, `--register-background` and `--extend-boundaries`.

The [raw counts](tiled-detector.json) include the exact stress cohort.
The [capped gap follow-up](corroborated-tile-gaps.md) tests independent
corroboration on the 71 frames a full tiled rerun still left uncovered.
