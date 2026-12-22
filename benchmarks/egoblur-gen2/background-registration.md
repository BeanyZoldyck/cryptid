# Two-sided background registration

The opt-in `propose --register-background` computes camera motion from
background feature tracks, excluding existing face-mask regions and a
small halo. Forward/backward checks and a spatially distributed RANSAC
fit are required. Strong image differences and failed fits break the
registered interval. Detections at most 45 frames away on **each** side
must agree at 0.55 IoU after projecting into the current frame. The
proposed mask encloses both boxes with a 12% margin. Propagated boxes are
not reused as anchors, and a one-sided detection cannot add a mask.

## Test sets

- **Unresolved stress cases:** the original pans, peeks, moving slits,
  and whip blur, using the same pose-assisted pipeline that left 300
  frames with zero visible-target coverage. The paired subset is
  determined from that baseline before registration.
- **New real-video holdout:** OTB `Freeman4` (283 frames) and `Girl` (500
  frames). Neither sequence was used to choose the registration settings.
  OTB provides one target rectangle per frame; some rectangles include
  hidden pixels, and other faces are not annotated. Thus the holdout
  measures rectangle coverage and area outside that target, rather than
  face segmentation or a false-positive rate.

## Results

Background registration reached **114 of the 300** frames with zero
coverage after pose. It fully covered 86, partly covered 28, and left
186 at zero. Spill is the mask area outside the visible face annotations
on the scored stress frames. The real-video rows instead report area
outside OTB's single annotated target.

| Stress set | Fully covered before → after | Zero coverage before → after | Outside-face area before → after |
|---|---:|---:|---:|
| Pan/peek | 728 → 755 / 814 | 21 → 8 | 22.76% → 23.31% |
| Moving slit | 260 → 352 / 618 | 277 → 176 | 13.40% → 17.71% |
| Whip blur | 8 → 8 / 10 | 2 → 2 | 20.74% → 20.74% |

On the paired subset of 277 previously uncovered slit frames,
registration masked 32.08% of visible target pixels and increased
outside-face area from 3.11% to 10.36%. `pan_04` recovered all 13 of its
remaining zero-coverage frames, including all 2,828 visible target
pixels on frame 62. `slit_07` frame 33 gained coverage of all 2,982
visible target pixels. By contrast, `slit_02` frame 75 still had none
of its 9,360 visible target pixels masked, and `peek_03` frame 21 still
had none of 5,430 pixels masked. The last two whip frames have no later
anchor and cannot be filled by a two-sided rule.

| New real-video holdout | Fully covered before → after | Zero coverage before → after | Outside-target area before → after |
|---|---:|---:|---:|
| Freeman4 | 268 → 268 / 283 | 5 → 0 | 12.70% → 15.53% |
| Girl | 500 → 500 / 500 | 0 → 0 | 80.72% → 80.72% |
| Combined | 768 → 768 / 783 | 5 → 0 | 26.36% → 28.62% |

Registration reached part of the target on all five previously missed
Freeman4 frames, covering 63.24% of their combined annotated target
pixels. It did not improve complete-frame coverage on the holdout.
Girl's already-high outside-target area came from the baseline pipeline;
registration added nothing to it. See the [raw counts](background-registration.json).
The [boundary follow-up](boundary-extrapolation.md) audits the 186 remaining
stress misses and tests a bounded one-sided fallback.

## Release verification

The actual `pan_04` proposal command generated 90 unapproved records and
fully covered the annotation on frame 62. Export rejected the plan at
frame 0 and did not create an MP4. All 16 tests passed, including
translation, a cut, disagreeing anchors, a missing side, and approval
remaining false with registration enabled.

## Reproduction

1. Download `Freeman4` and `Girl` from the
   [SNU OTB mirror](https://rvlab.snu.ac.kr/research/tracker_benchmark).
2. Run `uv run python scripts/build_otb_stress.py Freeman4.zip Girl.zip --out data/otb-registration`.
3. Run the standard EgoBlur, DSFD, head, and pose inference commands at
   stride 1. The two holdout sequences were run on the existing L4.
4. Add `--register-background` to `scripts/score_redaction_coverage.py`
   with the three proposal JSONL inputs `--dsfd`, `--heads`, and `--pose`.
   For the holdout, use `--detections data` and, for individual rows,
   `--clips Freeman4` or `--clips Girl`.
