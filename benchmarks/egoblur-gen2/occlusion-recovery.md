# Recovery on default EgoBlur misses

This follow-up only scores frames where EgoBlur Gen2 at 0.67416 did not have
an accepted box centred on the annotated target face. The input clips are
the original `faces-v0`, `peek4-v0`, and `minor-v0` videos.

## Major occlusion: DSFD at 0.30

The previous Colab L4 pass saved DSFD predictions at every third source frame.
345 of the 1,027 original major misses were sampled by that pass. Counts below
refer only to those 345 frames. A recovered box and the amount of visible
face covered by its rendering are separate measurements.

| Occlusion | Sampled EgoBlur misses | DSFD detected | Detected and covered ≥50% of visible face |
|---|---:|---:|---:|
| Behind an object | 267 | 76 | 73 |
| Cut off by frame edge | 78 | 6 | 6 |

In `peek_03` at 2.30 s, 33% of the face was visible; DSFD scored 0.97
and covered 94% of the visible annotation. In `pan_02` at 1.80 s, 25%
was visible at the frame edge and neither detector covered it.

## Minor occlusion: Gemini Decision 2 and EgoBlur at 0.30

Native MP4 input was used on all five original clips with actual minor misses.
Gemini was asked about half-second windows. The EgoBlur threshold was lowered
only at a Gemini score of at least 0.90. The sweep reused the saved EgoBlur
proposals from the same inputs.

| Clip | Default misses | Recovered with Gemini gate | Recovered with global 0.30 |
|---|---:|---:|---:|
| `arm_07` | 2 | 2 | 2 |
| `pass_06` | 1 | 1 | 1 |
| `pan_04` | 2 | 1 | 2 |
| `pan_05` | 3 | 0 | 1 |
| `pan_06` | 3 | 0 | 3 |
| **Total** | **11** | **4** | **9** |

Render and rescore with `uv run python scripts/render_occlusion_recovery.py`.
The per-frame results are in `occlusion-recovery.json`. A fresh full-frame L4
pass was attempted, but Colab refused allocation; the DSFD clips use the
previous L4 outputs.
