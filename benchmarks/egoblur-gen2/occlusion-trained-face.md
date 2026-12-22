# Occlusion-trained face detector

Fine-tuning recovered some difficult stress frames that the same starting
checkpoint missed. The additional masks also increased spill. This is a
proposal benchmark; publishing still requires explicit frame review.

## Method

- Start from [Lindevs YOLOv8n-face 1.0.1](https://github.com/lindevs/yolov8-face/releases/tag/1.0.1).
  Fine-tune for eight epochs on the existing NVIDIA L4 (Ultralytics 8.4.253,
  seed 2718, 416-pixel input, batch 32, mosaic and mixup disabled,
  `scale=0.25`). Select `best.pt` on synthetic validation.
- `scripts/build_partial_face_data.py` uses only WIDER Face **train**
  sources. Its disjoint 1,800-image training split contains 358 clean,
  631 edge-occluded and 811 slit-occluded crops; the 240-image validation
  split contains 40, 106 and 94 respectively. The boxes include the
  occluded parts. The evaluation clips were excluded from fine-tuning.
- Run each checkpoint over the same overlapping crops, with the existing
  tiled coordinate mapping and seam rejection. Score boxes above 0.25.
  Use single-frame additions only: the box core must be at most 5%
  covered by the baseline, with 12% padding per side and a cumulative
  per-frame rectangle budget of 12% of image area. Existing masks remain
  part of every comparison.
- Stress inference is restricted to the 71 known zero-coverage frames
  after the full DSFD tiled rerun, across the eight `slit-v0` clips.
  On fresh OTB FleetFace and Mhyang, both checkpoints are evaluated on
  every source frame without targeting annotated misses during inference.

## Stress result

| Method on the 71-frame cohort | Raw target-box hits | Fully masked | Zero coverage | Visible pixels still exposed | Outside-face area |
|---|---:|---:|---:|---:|---:|
| Full tiled baseline | — | 0 | 71 | 88,211 / 88,211 | 13.34% |
| Starting checkpoint, capped | 0 | 0 | 71 | 88,211 / 88,211 | 13.34% |
| Occlusion-trained checkpoint, capped | 42 | 15 | 45 | 54,133 / 88,211 | 19.02% |

Eleven additional frames gained some coverage. The added masks covered
34,078 target pixels and added 928,666 pixels outside **all** annotated
visible faces in the cohort. A box centered on the target is a
localization result; the mask gate, padding, and actual pixel coverage
are counted separately.

Thirteen of the 15 complete recoveries came from `slit_00`; the other
two came from `slit_07`. In `slit_05` frame 74, all 4,940 visible target
pixels remained exposed while the tuned detector added 13,132 outside
all annotated faces. In `slit_01` frame 10, the tuned masks covered
378 of 1,275 visible target pixels and added 26,068 outside-face pixels.

## Fresh footage

FleetFace and Mhyang were imported from the
[OTB dataset](https://rvlab.snu.ac.kr/research/tracker_benchmark). The
holdout baseline uses full-rate EgoBlur, DSFD, whole-head and pose proposals,
tracking, registration and guarded boundary extension. The full DSFD tiled
rerun was used as the stronger stress baseline only.

| Clip | Method | Complete target rectangles | Zero coverage | Outside-target area |
|---|---|---:|---:|---:|
| FleetFace | Baseline | 701 / 707 | 0 | 5.598% |
| FleetFace | Starting checkpoint | 701 / 707 | 0 | 5.709% |
| FleetFace | Occlusion-trained checkpoint | 701 / 707 | 0 | 11.429% |
| Mhyang | Baseline | 1,490 / 1,490 | 0 | 12.301% |
| Mhyang | Starting checkpoint | 1,490 / 1,490 | 0 | 12.302% |
| Mhyang | Occlusion-trained checkpoint | 1,490 / 1,490 | 0 | 18.156% |

The six incomplete FleetFace frames still exposed 5,052 annotated
rectangle pixels. Frame 647 alone exposed 1,122 of 36,465 pixels. In
frame 105, the tuned model added 41,423 pixels outside the target
rectangle and covered no new target pixels. OTB labels one rectangle,
so outside-target area is not a count of false-positive faces. Neither
sequence provides a real-video zero-coverage recovery test.

The tuned model helped with narrow synthetic occlusions, but the
coverage and spill results do not support enabling it by default.

## Release gate

All 30 unit tests passed. On `slit_00`, the real proposal plan had new
occlusion-trained masks on 32 of 90 frames. The exporter rejected the
unreviewed plan at frame 0 and created no MP4.

## Reproduction

Build the WIDER crops with `scripts/build_partial_face_data.py` and train
with `yolo detect train model=face-init.pt data=partial/data.yaml epochs=8
imgsz=416 batch=32 workers=4 device=0 seed=2718 mosaic=0 mixup=0 scale=0.25
plots=False`. Generate JSONL for both weights with
`scripts/compare_partial_detectors.py face --tiled --stride 1`. Use
`--include-slit --frames` with the prior-zero plan in
[`corroborated-tile-gaps.json`](corroborated-tile-gaps.json) for the stress
run. For OTB run without a frame plan. Pass both JSONL paths to
`scripts/score_redaction_coverage.py --partial-face` with the appropriate
baseline inputs. The [raw counts](occlusion-trained-face.json) include
the model checksums and per-method metrics.
