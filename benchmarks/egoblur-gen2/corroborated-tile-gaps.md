# Independently corroborated, capped tile gaps

This experiment is an alternative to the full tiled propagation rerun.
It keeps the pre-tiling masks and only proposes additions at local gaps.
The detector and mask rules were fixed before scoring the holdout:

- **Independent confirmation:** two-scale tiled DSFD and EgoBlur Gen2 must
  detect overlapping boxes on the same frame (IoU at least 0.35).
  Both scores must exceed 0.10 and at least one must exceed 0.25.
  Use the smaller box. Low scores alone do not supply anchors.
- **Gap only:** the core box may overlap the union of existing masks by
  at most 5% of its area. Apply the same check to projected proposals.
- **Bounded propagation:** require corroborated detections on both sides,
  at most two source frames away per side, in one visual shot. The
  endpoint boxes must agree at IoU 0.50. Interpolate the center and use
  the smaller width and height, without accumulating successive boxes.
- **Growth cap:** pad each side by 12%, clip to the frame, and abstain if
  a new rectangle would exceed 12% of the frame area in total additional
  proposals. The budget counts overlapping proposed rectangles in full,
  making it more conservative than a union-pixel limit.

The stress cohort is the **71** frames still at zero visible-target
coverage after the previous full tiled rerun. Two context frames on
each side provide potential propagation anchors. Existing DSFD tiles
are reused; only missing inference rows are regenerated. The fresh
holdout is OTB **David2** (537 frames). Its independent inference is
requested by the DSFD tile score and the local mask-gap rule, without
using target annotations. It uses a stride of two for the independent
model so propagation can fill intervening frames; all 537 frames are
scored. Its labels cover a target rectangle rather than all face pixels.

## Stress results

The L4 processed 120 stress frames, including context. It ran 24 new
tiled DSFD inferences and 120 independent tiled EgoBlur inferences.

| Rule, evaluated on the 71 previously uncovered frames | Fully covered | Zero coverage | Outside-face area |
|---|---:|---:|---:|
| Pre-tiling masks | 0 | 71 | 3.439% |
| Capped single-detector control | 0 | 70 | 3.540% |
| Independently corroborated direct additions | 0 | 71 | 3.439% |
| Independently corroborated additions and propagation | 0 | 71 | 3.439% |

Across all 1,442 stress frames, the corroborated rule matched the
pre-tiling metrics: 1,117 fully covered, 184 at zero, and 20.938% spill.
The previous full tiled rerun reached 1,175 fully covered and 71 at zero,
but with 26.411% spill. The capped alternative retains the old masks
without recovering the gains of the full rerun.

Of the 71 original misses, DSFD had a target-centered box above 0.10
in 23 frames and EgoBlur in one. They never did so on the same frame.
The models produced some corroborated box in 16 of the frames, but none
was centered on the target. In `slit_05` frame 74, both corroborated
boxes were on other faces already under masks. The target's 4,940
visible pixels were all exposed. Agreement between detectors is not
evidence that they found the face that is missing from the masks.
On that same frame, DSFD alone supplied a target-centered 0.758
proposal. The capped single-model control masked 3,770 of those 4,940
pixels; the independent vote discarded that recovery.
An annotation-only check found that a tight rectangle around the
visible target, padded by 12% on each side, fit within the frame budget
in all 71 misses. The largest took 7.793% of a frame. Thus the cap is
large enough for these visible regions when their location is known.

## Fresh holdout

All 537 David2 frames passed the annotation-free DSFD probe check;
the stride-two pass supplied tiled EgoBlur results on 269 frames, and
coverage was scored on the entire sequence.

| Method | Complete rectangles / 537 | Zero coverage | Outside-target area |
|---|---:|---:|---:|
| Pre-tiling masks | 537 | 0 | 3.80181% |
| Full tiled propagation rerun | 537 | 0 | 4.78661% |
| Capped single-detector control | 537 | 0 | 3.80356% |
| Independently corroborated direct additions | 537 | 0 | 3.80181% |
| Independently corroborated propagation | 537 | 0 | 3.80181% |

The holdout started with complete target-rectangle coverage, so it
tests unnecessary masking rather than recovery. The corroborated
method added no outside-target pixels; the full rerun added 406,145.

## Release verification

All 29 tests passed, including a test where a valid, corroborated gap
mask is present in an unreviewed plan. The actual `slit_05` run also
rejected its 90-frame unreviewed plan at frame 0 and created no MP4.

The [raw counts](corroborated-tile-gaps.json) include the exact
prior-zero cohort, the two probe plans, and the per-method metrics.

## Reproduction

1. Add `--tile-zero-frames unresolved.json` to the previous stress scoring
   command with `--tiles` to export the 71-frame cohort. Use those frames
   plus a two-frame context on both sides for both tiled models. A DSFD
   record from the previous run takes precedence; only 24 context frames
   needed fresh DSFD inference.
2. For David2, generate the usual whole-frame proposals and full-frame
   tiled DSFD JSONL for the new sequence. Run the scorer with
   `--gap-probe-frames probe.json` to select independent probes from the
   DSFD tiles and existing masks.
3. On the L4, run `scripts/compare_partial_detectors.py egoblur --tiled`
   with the Gen2 face weights and `--frames` for the desired plan. The
   EgoBlur crop preprocessing sets the model input size. Use stride 1
   on the stress context and stride 2 on the holdout probe plan.
4. Run `scripts/score_redaction_coverage.py` with `--register-background`
   and `--extend-boundaries`, the previous tile inputs in `--tiles`,
   the combined DSFD gap inputs in `--gap-dsfd` for stress, and the
   independently computed tiled EgoBlur outputs in `--gap-ego`.
