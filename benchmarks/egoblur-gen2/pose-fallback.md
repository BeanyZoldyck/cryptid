# Independent person-pose fallback

This test asks whether a person-pose model can locate a head in a frame
where the existing face, head, and optical-flow proposals leave the target
entirely uncovered. The original EgoBlur, DSFD, and head thresholds and the
12% whole-head margin were retained.

The fallback uses [Ultralytics YOLO11m-pose](https://github.com/ultralytics/assets/releases/tag/v8.3.0)
on full source frames at 640 model input size. It proposes a head rectangle
from confident ears, eyes, or shoulders (and uses hips for shoulder-based
orientation when available). The test compares keeping all rectangles to
keeping only those with IoU below 0.25 against existing masks. The opt-in
`propose --pose` keeps all these suggestions for review and never marks a
frame reviewed.

## Split and measurements

- **Documented failures:** the same eight pans, two peeks, eight moving slits,
  and one motion-blur sequence as the earlier whole-head test. The
  previously zero-coverage subset is selected from the unmodified baseline
  before scoring the pose additions.
- **Separate holdout:** OTB `FaceOcc1` and `FaceOcc2`, respectively 892 and
  812 frames with physical occlusion, pose change, and headwear. Neither
  was used to select the 12% margin or the pose geometry. OTB annotates one
  target rectangle, often including pixels behind an occluder. Its coverage
  is therefore rectangle coverage, not a measurement of visible-face
  segmentation, and outside-target area is not a false-positive rate.

## Results

Both variants recovered the same six of **306** previously zero-coverage
frames, all on moving slits. Two were fully covered. Rejecting overlapping
pose rectangles did not change these counts.

| Previously uncovered set | Frames | Pose added some coverage | Pose fully covered | Still zero coverage |
|---|---:|---:|---:|---:|
| Pans and peeks | 21 | 0 | 0 | 21 |
| Moving slit | 283 | 6 | 2 | 277 |
| Whip blur | 2 | 0 | 0 | 2 |

On the 283 previously uncovered slit frames, the union recovered 2.14% of
the visible target pixels. Area outside visible face annotations on those
frames rose from 2.72% to 3.34%. The biggest complete recovery was `slit_02`
frame 16 (zero-based), which went from zero to all 8,673 visible target
pixels masked. The earlier counterexamples still had no coverage:
`peek_03` frame 21 (5,430 visible pixels), `slit_02` frame 75 (9,360), and
`whip_00` frames 8 and 9 (34,344 each).

| Separate holdout | Fully covered before pose | Fully covered with all pose candidates | Outside target before | Outside target with pose |
|---|---:|---:|---:|---:|
| FaceOcc1 | 449/892 | 540/892 | 9.00% | 10.28% |
| FaceOcc2 | 753/812 | 805/812 | 18.36% | 20.22% |
| Both | 1,202/1,704 | 1,345/1,704 | 12.82% | 14.34% |

The baseline already partly covered every holdout target. The
IoU-filtered variant changed neither holdout score; all 143 additional
fully covered rectangles came from retaining overlapping proposals and
using them to cover the edges. This improves the mask when pose can see
face or body landmarks. It does not solve long intervals with no usable
landmarks or heavy motion blur. See the [raw counts](pose-fallback.json),
including total coverage, zero-coverage counts, and spill.
The [background-registration follow-up](background-registration.md) tests
the 300 frames that pose still leaves entirely uncovered.

The actual CLI produced 892 FaceOcc1 review records with pose enabled.
Export rejected the unreviewed plan at frame 0 and created no MP4. The
13-test suite passes, including a pose-only proposal in an otherwise
empty frame that still cannot approve or release that frame.

## Reproduction

1. Download [FaceOcc1](https://drive.google.com/file/d/1fXprbfNSSUm2WuwyX21Q0mLJqX30Y1S0/view)
   and [FaceOcc2](https://drive.google.com/file/d/1wMGWUtiGqnFMbFBFLb-hgnCWzezYRCgg/view).
2. Run `uv run python scripts/build_otb_stress.py FaceOcc1.zip FaceOcc2.zip --out data/otb-faceocc`.
3. Run `scripts/run_egoblur.py` and the `dsfd`, `head`, and `pose` modes
   of `scripts/compare_partial_detectors.py` at stride 1 on the L4. Use
   `--include-slit` for the moving-slit clips. Put the holdout's EgoBlur
   output in `data/otb-faceocc/detections/`.
4. Score with `scripts/score_redaction_coverage.py`, passing the same
   `--dsfd`, `--heads`, and `--pose` proposals. Add `--detections data`
   for the OTB holdout and `--clips FaceOcc1` or `--clips FaceOcc2` to
   reproduce the individual sequence rows.
