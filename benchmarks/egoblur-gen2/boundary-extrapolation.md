# One-sided boundary extrapolation and registration miss audit

`propose --extend-boundaries` suggests a region within three frames of a
clip edge or a strongly supported visual cut. It requires two original
detections on the same side with at least 0.55 IoU. It extrapolates their
center motion, rejects movement above 20% of the box size per frame on
either axis, and pads the latest box by 10% plus four percentage points
per extrapolated frame. Propagated boxes never become anchors.

An appearance discontinuity blocks propagation across the interval.
The guarded variant opens a new extrapolation boundary only when
both coarse luminance change and structural correlation indicate a cut.
It does not treat a failed background fit as a visual cut. These are
proposal rules, and every output frame still requires explicit review.

## Audit of the 186 zero-coverage stress frames

The audit uses annotations only to identify actual target detections:
the center of the original box must fall inside the target annotation
on a frame where it is visible. For zero-coverage frames it asks,
in order, whether the 45-frame window contains such a detection on each
side, whether both sides are connected by background registration, and
whether the resulting projections agree. Counts are mutually exclusive;
“missing” takes precedence when a frame also has a registration break.

| After two-sided registration | Pan/peek | Moving slit | Whip | Total |
|---|---:|---:|---:|---:|
| Missing target detection on at least one side | 8 | 164 | 2 | 174 |
| Background registration disconnected available detections | 0 | 8 | 0 | 8 |
| Registered detections disagreed | 0 | 3 | 0 | 3 |
| Detections agreed but did not result in target coverage | 0 | 1 | 0 | 1 |

The guarded extension fully masked both previously zero-coverage whip
frames, with **34,344/34,344** visible target pixels inside the mask on
each. Across the ten whip frames, complete coverage went from 8/10 to
10/10 and outside-face mask area rose from 20.74% to 27.08%. On the two
recovered frames alone, 31.74% of frame area outside the annotations
was newly masked. The pan/peek and slit results were unchanged, leaving
**184** completely uncovered stress frames.

## Fresh holdout and a counterexample

The L4 holdout uses OTB `BlurFace` (493 frames) and `DragonBaby` (113
frames), neither used in earlier redaction tests. Their single annotated
target is a rectangle, so outside-target mask area includes any other,
unannotated faces. All variants were evaluated on the same decoded
frames and stored proposals.

| Method | Fully covered rectangles / 606 | Zero coverage | Area outside annotated target |
|---|---:|---:|---:|
| Two-sided registration | 604 | 1 | 9.729% |
| One-sided extension at any suspected cut or clip edge | 604 | 1 | 9.862% |
| Guarded one-sided extension | 604 | 1 | 9.751% |

In `DragonBaby` frame 47 (zero-based), neither variant covered any of
the 4,550 annotated target pixels. The first, permissive version treated
a large luminance change as a shot edge and added 44,732 pixels of mask
outside the target. The guarded variant rejected that extrapolation,
removing all of the extra mask on that frame. This guard was chosen
after examining the case; the guarded row is a post-hoc check on the
same holdout. On the complete holdout, `BlurFace` remained at 493/493
complete and `DragonBaby` at 111/113.

## Verification and reproduction

The actual guarded `whip_00` proposal contained both recovered masks.
The CLI rejected its unreviewed plan at frame 0 and did not create an
MP4. The 20 tests cover extrapolation in both directions, the
three-frame limit, low-contrast cuts, ambiguous cut rejection, cause
classification, and the existing review gate.

1. Download `BlurFace` and `DragonBaby` from the
   [SNU OTB mirror](https://rvlab.snu.ac.kr/research/tracker_benchmark).
2. Run `uv run python scripts/build_otb_stress.py BlurFace.zip DragonBaby.zip --out data/otb-boundaries`.
3. Run EgoBlur, DSFD, head and pose inference at stride 1 on the L4
   and save the EgoBlur JSONs under `data/otb-boundaries/detections`.
4. Score with `scripts/score_redaction_coverage.py` using `--register-background`
   and `--extend-boundaries` with the `--dsfd`, `--heads` and `--pose`
   inputs. Use `--detections data` for the OTB holdout. The
   [raw counts](boundary-extrapolation.json) include both boundary variants.

The [tiled-detector follow-up](tiled-detector.md) tests new detections
on the 172 stress frames still uncovered for lack of target anchors.
