# GD2 slit intervals and proportional padding

Gemini Decision 2 inspected native video in half-second intervals, without
annotations. We tested two prompts: a moving slit that reveals a face, and
a moving slit based on foreground geometry alone. Both use the existing
0.85 gate. The decision supplies time intervals. The spatial mask comes
from ordinary EgoBlur, DSFD and head anchors.

For each positive run, collect spatially stable boxes observed on at least
three distinct frames (anchor IoU ≥0.60). Use their median box with margins
of 18% horizontally, 22% above and 35% below. For proportional padding,
the allowed distance to the nearest anchor is the positive run's duration,
capped at 2.5 seconds. The run can extend at each end by half that radius.
Both the search and the output stay within one visual shot. Large
thumbnail changes stop the carry, and extra mask area is capped at 12% of
the frame. The fixed comparison uses the same spatial rule with a
three-frame radius and extension.

## First failure: `slit_00`

| Method | Complete / 73 | Zero coverage | Visible pixels exposed | Cumulative face-box exposure |
|---|---:|---:|---:|---:|
| Latest tight-bracket pipeline | 39 | 13 | 27,739 | 68.84% |
| GD2 face-slit gate, fixed padding | 39 | 13 | 27,554 | 68.55% |
| GD2 face-slit gate, proportional padding | 64 | 0 | 355 | 0.68% |
| Proportional padding without GD2 | 64 | 0 | 355 | 0.68% |

Cumulative exposure is the union of unmasked visible pixels aligned by
the annotations. It is not a recognizability measurement. The new mask
added 348,518 pixels outside annotated visible faces, 2.07 percentage
points of evaluated frame area. The worst remaining frame exposed 57
target pixels; total coverage is still incomplete on nine frames.

## Stress and holdout

| Cohort | Method | Fully covered | Zero coverage | Spill |
|---|---|---:|---:|---:|
| Eight original slit clips, 618 frames | Latest | 422 | 44 | 31.01% |
| | GD2 face-slit gate, fixed padding | 453 | 44 | 31.70% |
| | GD2 face-slit gate, proportional padding | 478 | 31 | 32.36% |
| | GD2 geometry-only gate, proportional padding | 438 | 42 | 31.30% |
| | Proportional padding without GD2 | 494 | 31 | 33.41% |
| Three held-out slit clips, 231 frames | Latest or either GD2 prompt with proportional padding | 118 | 28 | 41.38% |
| | Proportional padding without GD2 | 123 | 28 | 42.40% |

Neither GD2 prompt flagged a bin on any of the three held-out slit
clips at 0.85. Neither flagged the three non-slit checks (peek, pan,
moving bar). In the two non-slit clips with full spatial records, gated
padding added no mask pixels; ungated padding raised spill from 8.33%
to 12.03%. The gain on `slit_00` came from carrying the existing
spatial anchors, while the gate reduced spill across clips and missed
many valid slit intervals. For example, `slit_05` never passed either
gate, including frame 75 with 4,225 exposed target pixels.

All 33 unit tests passed. An actual 90-frame `slit_00` plan with the
new masks on 61 frames was rejected at frame 0; no MP4 was created.

## Reproduction

Use `scripts/scan_slits.py` to generate Gemini probabilities
(`--geometry-only` for the alternate prompt). Pass the output to
`scripts/score_redaction_coverage.py --slit-decisions` alongside the
[tight-bracket benchmark](tight-partial-brackets.md) inputs. The
[raw results](gd2-proportional-slit.json) include the saved probabilities.
