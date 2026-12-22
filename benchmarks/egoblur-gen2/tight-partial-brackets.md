# Tight temporal brackets for face-mask gaps

This follow-up starts from the masks in the
[occlusion-training benchmark](occlusion-trained-face.md). It tests
whether the tuned detector can supply a useful location on a missed
frame via detections on either side of that frame.

- Require a tuned-model box above 0.25 within three source frames on each
  side of the gap, both in the same visual shot. Require endpoint IoU of
  at least 0.50. Interpolate their centers and use the smaller width and
  height. Projected boxes never become anchors.
- Add at most one box per frame, preferring the closest pair and using
  detector confidence and agreement to break ties. Use no extra margin.
  The clipped rectangle must occupy at most 4% of the frame, and at
  most 5% of its own area can already be masked. These are geometric
  bounds on added mask area; annotations are used only for scoring.
- Reuse the 71 prior full-tile misses and their saved direct proposals.
  The 45 frames left at zero after the tuned direct pass select stress
  inference windows of three frames each way. Both the entire stress
  sequence set and the exact 45-frame cohort are scored.
- The fresh holdout has three 90-frame generated videos with moving slits
  over previously unused WIDER Face validation images. It uses full-rate
  inference, with no frame selection by annotation. Coverage is computed
  from each clipped target rectangle minus the known occluder polygons.
  This is a synthetic occlusion holdout using real source photos.

## Results

The existing L4 generated tuned predictions for 127 stress frames
including context and all six sets of predictions for 270 fresh source
frames. The holdout has 231 frames with a visible target; 39 frames with
no visible target are excluded from this coverage and spill comparison.
Spill is the fraction of evaluated frame area masked outside every
annotated visible face.

| Cohort | Method | Fully covered | Zero coverage | Spill | Added spill vs. direct |
|---|---|---:|---:|---:|---:|
| 45 stress misses | Tuned direct masks | 0 | 45 | 22.80% | — |
| 45 stress misses | Plus tight brackets | 0 | 44 | 22.94% | 14,343 px |
| 231 fresh frames | Full tiled baseline | 114 | 48 | 35.01% | — |
| 231 fresh frames | Tuned direct masks | 118 | 32 | 40.66% | — |
| 231 fresh frames | Plus tight brackets | 118 | 28 | 41.38% | 380,034 px |
| 32 fresh misses after direct | Tuned direct masks | 0 | 32 | 18.78% | — |
| 32 fresh misses after direct | Plus tight brackets | 0 | 28 | 19.83% | 77,067 px |

On the 45 stress misses, the brackets covered 1,302 of 46,184 previously
exposed target pixels. Across all 618 evaluated stress frames, complete
coverage stayed at 422 and the brackets added 51,125 spill pixels.
On the 32 fresh misses, they covered 6,572 of 96,424 previously exposed
target pixels. The additional coverage was partial in every recovered
frame. The refinement does not support automatic release or promotion
to the default pipeline.

### Counterexamples

- `slit_00` frame 14: the bracket recovered 1,302 of 1,820 visible pixels,
  and added 3,348 spill pixels.
- `slit_05` frame 75: the bracket added 8,175 spill pixels while all 4,225
  visible target pixels stayed exposed.
- Fresh `fresh_02` frame 75: the bracket covered 2,409 of 4,688 previously
  exposed pixels. Frame 68 of that clip still exposed all 8,276 visible
  target pixels.
- Fresh `fresh_01` frame 6: target coverage stayed at 8 of 80 visible
  pixels, while the bracket added 9,118 spill pixels. A stable location
  agreed on across frames can still be the wrong location.

All 32 tests passed. A real 90-frame `slit_00` review plan contained
tight-bracket additions on six frames. The exporter rejected it at frame
0 because it was unreviewed, and no MP4 was created.

## Reproduction

Build the holdout with `make_slit_clips.make_clip` and the face sources,
angles and slit widths in the [raw counts](tight-partial-brackets.json).
Initialize
`random.Random(8421)` and shuffle a 174-element list first to reproduce
the state following source selection. Use the usual `build_dataset.Textures`
over all WIDER validation records with faces and `random.Random(8422)`.
Build in manifest order. Use the existing WIDER split and validation
archives without relocating the face boxes.

On the L4, use `scripts/compare_partial_detectors.py face --tiled --stride 1`
with the fine-tuned checkpoint from the occlusion-training experiment.
For stress, add `--include-slit --frames <45-frame-plan> --frame-context 3`.
For the fresh holdout, include every frame for the usual full tiled
baseline and both face checkpoints. Pass the tuned context JSONL as
`--partial-context` to `score_redaction_coverage.py` with the existing
`--partial-face` pair and `--tiles` inputs. On the holdout, the full
tuned JSONL also supplies the context.
