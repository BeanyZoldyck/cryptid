# Recovery on default EgoBlur misses

This follow-up only scores frames where EgoBlur Gen2 at 0.67416 did not have
an accepted box centred on the annotated target face. The input clips are
the original `faces-v0`, `peek4-v0`, and `minor-v0` videos. All pan misses are
major frame-edge truncations, even when at least half the face remains in frame.

## Major occlusion: DSFD at 0.30

The previous Colab L4 pass saved DSFD predictions at every third source frame.
345 of the 1,035 major misses were sampled by that pass. The eight pan misses
previously counted as minor fell between samples, so their reclassification
does not change the table below. A recovered box and the amount of visible
face covered by its rendering are separate measurements.

| Occlusion | Sampled EgoBlur misses | DSFD detected | Detected and covered ≥50% of visible face |
|---|---:|---:|---:|
| Behind an object | 267 | 76 | 73 |
| Cut off by frame edge | 78 | 6 | 6 |

In `peek_03` at 2.30 s, 33% of the face was visible; DSFD scored 0.97
and covered 94% of the visible annotation. In `pan_02` at 1.80 s, 25%
was visible at the frame edge and neither detector covered it.

## Minor occlusion: Gemini Decision 2 at 0.85 and EgoBlur at 0.25

The two original clips with minor misses were scored using Gemini Decision 2
probabilities from their native MP4 inputs. The EgoBlur threshold was lowered to
0.25 in each half-second window with a Gemini score of at least 0.85. The sweep
reused the saved EgoBlur proposals from the same inputs.

| Clip | Default misses | Recovered with Gemini gate | Recovered with global 0.25 |
|---|---:|---:|---:|
| `arm_07` | 2 | 2 | 2 |
| `pass_06` | 1 | 1 | 1 |
| **Total** | **3** | **3** | **3** |

Render and rescore with `uv run python scripts/render_occlusion_recovery.py
--decisions benchmarks/egoblur-gen2/occlusion-recovery.json
--out data/occlusion-recovery-ct085-025`. The results JSON contains the
per-frame scores and the saved Gemini probabilities. The DSFD clips use the
previous L4 outputs.

The [temporal recovery follow-up](temporal-recovery.md) sweeps the DSFD pan
threshold and compares short EgoBlur padding with spatially gated recovery.
