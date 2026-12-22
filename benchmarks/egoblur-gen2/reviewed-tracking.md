# Motion-guided proposals and reviewed export

EgoBlur at 0.67416 supplies the first anchors, with optional additions from
DSFD above 0.25 and a head detector above 0.35 where they do not overlap
existing anchors at 0.25 IoU. Sparse optical flow propagates anchors in both
directions for up to 15 frames, stops at strong image discontinuities or unreliable flow,
and grows the proposed mask with time since the anchor. This supplies
review candidates, not an automatic release decision.

## Fresh L4 test on the stress clips

DSFD and the [Idiap YOLO11m head detector](https://huggingface.co/Idiap/HeadTracking)
ran on every source frame. The Idiap weights are CC BY-NC 4.0; they were
used for evaluation only and are not a dependency of the export command.
Mask coverage scores are pixel-weighted across visible target regions;
full frames need every annotated visible pixel inside a mask. Spill is mask
area outside the union of visible face annotations.

| Set | Candidate method | Visible pixels covered | Fully covered frames | Zero-coverage frames | Spill |
|---|---|---:|---:|---:|---:|
| 8 pans + 2 anchorless peeks | Three-frame bridge, padded box | 80.0% | 371/814 | 309 | 3.95% |
| Same | Optical flow with EgoBlur | 91.4% | 505/814 | 161 | 4.25% |
| Same | Optical flow with EgoBlur and DSFD | 97.1% | 555/814 | 59 | 5.72% |
| Same | Optical flow with EgoBlur, DSFD and heads | 98.2% | 580/814 | 21 | 7.83% |
| Same | Add whole-head envelopes | 99.2% | 722/814 | 21 | 20.39% |
| 8 moving slits | Three-frame bridge, padded box | 33.9% | 58/618 | 487 | 2.29% |
| Same | Optical flow with EgoBlur, DSFD and heads | 60.8% | 224/618 | 283 | 10.87% |
| Same | Add whole-head envelopes | 61.0% | 235/618 | 283 | 12.25% |
| Motion blur | Three-frame bridge, padded box | 40.0% | 4/10 | 6 | 2.04% |
| Same | Optical flow with EgoBlur, DSFD and heads | 80.0% | 8/10 | 2 | 9.96% |
| Same | Add whole-head envelopes | 80.0% | 8/10 | 2 | 19.05% |

Counterexamples with all three sources enabled:

- `peek_03` frame 21 (0.70 s): zero coverage even though 20.7% of the face
  annotation was visible (5,430 pixels).
- `slit_02` frame 75 (2.50 s): zero coverage on 9,360 visible pixels.
- `whip_00` frames 8 and 9: zero coverage with the whole face annotation
  visible (34,344 pixels per frame).

Numbers are zero-based source frame indices. These failures cannot be
inferred from a high coverage average or a low-confidence score.
The [stress-run counts](reviewed-tracking-stress.json) include the intermediate
variants and raw exposure and spill counts.

## Export verification

For `pan_04`, the default release command rejected the unreviewed plan and
created no MP4. In a separate test, boxes were supplied from benchmark
annotations to emulate a complete review. The mask covered **1,278,054 of
1,278,054 annotated visible pixels** across all faces on all 90 decoded
frames, with zero masked pixels outside those annotations before encoding.
The produced 640×360 MP4 decoded to all 90 frames at 30 fps. This measures
consistency with the annotations; the contact sheet shows that hair and
ears outside those annotations can remain visible. Review a larger region
when the release target includes the whole head.

Unit tests exercise bidirectional motion, a cut, chunk boundaries, opaque
replacement, and rejection of unapproved, missing, stale, or malformed
reviews. Output is linked into place only after a complete encode and
decode check. There is no detector-only claim of complete redaction.

## Real-video evaluation

The OTB `David` and `Dudek` arrays are real camera sequences with per-frame
target rectangles. `David` uses the 471 annotated frames 300–770, and
`Dudek` uses all 1,145 annotated frames. OTB tracks one target, and does
not label visible face pixels or all other faces. The metric is therefore
coverage of the published target rectangle clipped to the frame.
The rebuild script preserves the image order and annotation offsets and
assigns 30 fps for encoding; metrics are measured per frame.

| Set | Method | Target rectangle covered | Fully covered frames | Frame area outside the target rectangle |
|---|---|---:|---:|---:|
| David | EgoBlur default ellipse | 83.31% | 0/471 | 0.43% |
| David | Optical flow with EgoBlur, DSFD and head fallback | 99.95% | 464/471 | 4.00% |
| David | Add whole-head envelopes | 100% | 471/471 | 12.50% |
| Dudek | EgoBlur default ellipse | 50.21% | 0/1,145 | 0.03% |
| Dudek | Optical flow with EgoBlur, DSFD and head fallback | 81.82% | 0/1,145 | 0.82% |
| Dudek | Add whole-head envelopes | 100% | 1,145/1,145 | 4.96% |

`--whole-head` keeps head boxes even where a tighter face detection already
exists. A 12%-per-side margin was the smallest tried in the follow-up
sweep that fully covered both real sequences. The margin was selected on
these examples, so this is evidence that the whole-head mode can reach
complete annotation coverage on these videos, not an independent
generalization result for that margin. Mask area outside the single target
rectangle can include other faces that OTB does not annotate. The moving
slit and whip counterexamples still have zero-coverage frames in this mode.
The [independent pose fallback](pose-fallback.md) tests those remaining
misses and evaluates complete rectangle coverage on a separate holdout.

See the [real-video counts](reviewed-tracking-otb.json).

### Reproduce the real-video benchmark

1. Download the `David` and `Dudek` archives from the
   [SNU OTB mirror](https://rvlab.snu.ac.kr/research/tracker_benchmark).
2. Run `uv run python scripts/build_otb_stress.py David.zip Dudek.zip`.
3. Produce EgoBlur proposals with `scripts/run_egoblur.py`, and DSFD and
   Idiap head proposals with `scripts/compare_partial_detectors.py` using
   `--stride 1`. Copy the generated `egoblur/*.json` to
   `data/otb-faces/detections/`, then score the predictions:

   ```sh
   uv run python scripts/score_redaction_coverage.py otb-faces \
     --detections data --dsfd data/otb-faces/dsfd.jsonl --heads data/otb-faces/heads.jsonl
   ```
