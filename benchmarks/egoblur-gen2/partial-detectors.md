# Partial face detectors on the Colab L4

Sampled every third frame of all 56 `faces-v0`, `peek4-v0`, and `minor-v0` clips.
The analysis includes 365 major object-occlusion frames, 80 major frame-edge
truncation frames, and 444 minor frames. A detection is a kept box centred in the
target face annotation; this is distinct from adequate face coverage. The
face-free test used 107 visually reviewed, annotation-free crops from separate
WIDER source images, with one crop per image. Crops include backgrounds, clothes,
and body parts. The false-positive rate is the share of those crops with at least
one detection. Bounds are exact one-sided 95% binomial upper bounds, conditional
on the negative sample; they do not establish a bound on general footage.

| Detector, threshold | Face-free crops with ≥1 box | 95% upper | Major object | Major edge | Minor |
|---|---:|---:|---:|---:|---:|
| EgoBlur, 0.67416 | 6/107 | 10.77% | 98/365 | 2/80 | 443/444 |
| EgoBlur, 0.50 | 8/107 | 13.09% | 132/365 | 2/80 | 444/444 |
| EgoBlur, 0.30 | 14/107 | 19.70% | 145/365 | 13/80 | 444/444 |
| CAFACLite-BB4, 0.67416 | 3/107 | 7.09% | 87/365 | 5/80 | 430/444 |
| CAFACLite-BB4, 0.50 | 6/107 | 10.77% | 102/365 | 6/80 | 432/444 |
| DSFD, 0.67416 | 2/107 | 5.77% | 144/365 | 5/80 | 442/444 |
| DSFD, 0.50 | 4/107 | 8.35% | 163/365 | 6/80 | 443/444 |
| DSFD, 0.30 | 6/107 | 10.77% | 174/365 | 8/80 | 444/444 |

At 6 false-positive negative crops, DSFD detected 174 major in-frame
occlusions, compared with 102 for CAFACLite and 98 for EgoBlur. It still missed
more than half, and detected only 8 of 80 major frame-edge truncations.
CAFACLite at 0.10 detected 44 of 80 truncations but fired on 52 of 107
negative crops, so that globally applied setting is not comparable.

The earlier Gemini trial did not include face-free clips. Its global 0.30 and
gated 0.30 settings each had two unmatched boxes on two of ten clips. Those
are annotation-based counts, not false-positive rates.

`scripts/compare_partial_detectors.py` ran CAFACLite-BB4 and DSFD on the
L4 and ran EgoBlur Gen2 there on the negative controls; the video comparison
uses the existing EgoBlur proposals at exactly the sampled frame indices.
CAFACLite used upstream revision `5733ed0`, all four heads combined by max
score, and single-scale 800/1200 resize. DSFD used revision `382de8f` and the
WIDERFace ResNet-152 weights. EXAFace was not substituted silently: its
project-linked Drive required sign-in and no public checkpoint was verified.
Run `uv run --with scipy python scripts/score_partial_detectors.py` with the
prediction JSONL paths to regenerate the quantitative report.
