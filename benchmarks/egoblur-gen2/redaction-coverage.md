# Where face redaction falls short of full coverage

Here **1.0** means every visible annotated face pixel is inside the mask on
every evaluated frame. Box recall and aggregate pixel coverage are reported
separately: a high average can hide an entirely exposed face.

## Real occlusion holdout

The L4 pass uses 120 WIDER FACE validation images with real partial or heavy
occlusion and no source-image overlap with the benchmark videos. Detection
hits use one-to-one matches at IoU ≥0.30; the edge subset has annotations
touching an image border and is not a camera-pan benchmark. WIDER labels
rectangles and occlusion categories, so pixel coverage here means coverage
of the annotated box. True visible-face coverage, false positives on video,
and temporal gate performance cannot be measured from these stills.

| Method | Partial faces detected / 315 | Heavy faces detected / 501 | Edge-touching subset detected / 36 | Outside-box area |
|---|---:|---:|---:|---:|
| EgoBlur 0.67416 | 139 | 116 | 9 | 0.148% |
| EgoBlur global 0.25 | 173 | 176 | 10 | 0.218% |
| EgoBlur 0.25 in DSFD 0.30 regions | 172 | 173 | 9 | 0.190% |
| DSFD 0.30 | 256 | 343 | 19 | 0.674% |
| DSFD 0.25 | 259 | 355 | 21 | 0.687% |

The spatial gate kept the global setting's improvement on almost all these
occluded faces, with less area masked outside all valid face boxes. This
compares filtering full-frame proposals and uses no Gemini decisions.
DSFD 0.25 was a better localizer than gated EgoBlur, but its ellipse still
covered only 63.5% of the heavily occluded annotation pixels. Rendering the
gated EgoBlur output with boxes padded 10% on each side raised heavy
annotation coverage from 52.6% to 70.9%; it fully masked 106 of 501 heavy
annotations and increased outside-box area from 0.190% to 2.129%.
Outside-box area is a spill proxy, not a false-positive rate. DSFD was trained
on WIDER FACE; these images are from its validation split, so the dataset
is familiar even though the images are held out.

## Video stress cases

The moving-slit clips were excluded from the temporal recovery benchmark,
but they reuse its `peek` faces with new occluder geometry. The whip test is
one synthetic clip with increasing motion blur. These are stress tests
of occlusion and motion, not an independent real-video sample. The video
results use saved EgoBlur Gen2 boxes and score its ellipse and alternate
mask shapes against the same frame annotations. Masked-pixel percentages
are weighted by the number of visible target pixels in each frame.

| Dataset | Method | Visible target pixels masked | Fully masked frames | Zero-coverage frames | Outside-face area |
|---|---|---:|---:|---:|---:|
| Minor occlusion | Default ellipse | 72.3% | 0/2,160 | 2/2,160 | 0.97% |
| Minor occlusion | 3-frame bridge, box + 10% each side | 99.2% | 1,578/2,160 | 0/2,160 | 6.50% |
| Moving slit | Default ellipse | 26.5% | 5/618 | 490/618 | 0.98% |
| Moving slit | 3-frame bridge, box + 10% each side | 33.9% | 58/618 | 487/618 | 2.29% |
| Moving slit | 15-frame bridge, box + 10% each side | 35.9% | 65/618 | 477/618 | 2.54% |
| Moving slit | 3-frame bridge plus one-sided holds, padded box | 53.1% | 109/618 | 392/618 | 4.09% |
| Moving slit | Oracle selects target-centered saved proposals, padded box | 57.7% | 116/618 | 370/618 | 4.92% |
| Motion blur | Default ellipse | 28.9% | 0/10 | 6/10 | 0.03% |
| Motion blur | 3-frame bridge, box + 10% each side | 40.0% | 4/10 | 6/10 | 2.04% |
| Motion blur | 3-frame bridge plus one-sided holds, padded box | 70.0% | 7/10 | 3/10 | 3.81% |

The proposal oracle uses the annotations only to pick stored boxes. It shows
that even perfect threshold selection among target-centered saved proposals
would leave substantial coverage gaps with this mask shape. The 10% box
margin helps when detections exist, but its area cost is too high to apply
indiscriminately.

An audit of the default detections found no target-centered anchor anywhere
in `peek_03` or `peek_06`, and found runs of 42 visible misses in `pan_04`
and 39 in `slit_02`. Extending a short bridge cannot cover an entire track
that has no anchor.

## What needs to change

The next change to test is an offline face/head track through each shot. Use
clear face detections as anchors in both directions and use head/person
proposals to locate a face when it has no face-box anchor. Size the mask
from the track's position uncertainty, including at frame edges and during
blur, instead of using the same short hold or margin on every face. Keep
tight coverage where the track is well localized. An opaque replacement
is appropriate when the release requirement is removal of the original
pixels; this benchmark measures geometry, not how much detail survives a
blur. A zero-exposure release requirement also needs an abstention path:
review uncertain regions, or withhold the affected span when it cannot be
verified. Detector confidence alone cannot certify that no face was missed.

## Reproduction

```sh
uv run python scripts/score_redaction_coverage.py \
  faces-v0 peek4-v0 minor-v0 slit-v0 speed-v0
```

For the still-image comparison, run `scripts/compare_partial_detectors.py`
with `--images data/faces-v0/images/real_occluded --floor 0.05` for both
EgoBlur Gen2 and DSFD. Add `--real-stills EGO_JSONL DSFD_JSONL` to the score
command. It excludes any still whose WIDER source is used in a video
manifest. The geometry and confidence thresholds can be rescored from the
JSONL without a GPU.

[`redaction-coverage.json`](redaction-coverage.json) contains the raw counts.
