# cryptid

Irreversible face removal for video that holds up under occlusion: when only part of a
face is visible, that part must still be removed.

[![EgoBlur Gen2 vs. Cryptid on a moving slit, with side-by-side reconstructions](docs/media/egoblur-vs-cryptid-preview.gif)](docs/media/egoblur-vs-cryptid-gaussian.mp4)

[Watch the full eight-clip comparison](docs/media/egoblur-vs-cryptid-gaussian.mp4).

## Reviewed redaction export

Use saved EgoBlur detections to propose opaque face masks. The optional DSFD
and head inputs add candidate anchors for faces EgoBlur misses.
With `--heads heads.jsonl --whole-head`, it also proposes larger masks
around detected heads that already have a tight face box.
Use `--pose pose.jsonl` to include independent person-pose candidates
for review. See the [pose fallback benchmark](benchmarks/egoblur-gen2/pose-fallback.md)
for the coverage and spill trade-off.
Use `--register-background` to propose masks where background-aligned
detections on both sides of a gap agree. See the
[registration benchmark](benchmarks/egoblur-gen2/background-registration.md).
Use `--extend-boundaries` for the optional three-frame one-sided
[boundary fallback](benchmarks/egoblur-gen2/boundary-extrapolation.md).

```sh
uv run python scripts/redact_reviewed.py propose input.mp4 egoblur.json review.json
# Inspect the actual source frame and its proposed boxes. This PNG is private.
uv run python scripts/redact_reviewed.py inspect input.mp4 review.json 0 frame-0.png
# Correct the boxes and mark each inspected frame "reviewed": true.
uv run python scripts/redact_reviewed.py render input.mp4 review.json redacted.mp4
```

Review every frame for faces the proposal missed, including frames with no
boxes. Boxes are `[left, top, right, bottom]` in source pixels, with the right
and bottom edges excluded. The renderer verifies the reviewed source frame
bytes, uses opaque replacement, and only publishes after processing the
entire reviewed sequence. It writes a video-only MP4 at the reported
source frame rate; variable frame timing is normalized. The review JSON
must come from a trusted reviewer. The software cannot verify that the
reviewer marked every face correctly.

See the [tracking benchmark](benchmarks/egoblur-gen2/reviewed-tracking.md)
for the coverage and spill measurements, including counterexamples.

## Face masks during occlusion

Cryptid uses more than 1 detector to find faces. It can carry a mask
across frames when an object hides part of a face.

1. **Face detectors.** Cryptid uses the default EgoBlur Gen2 threshold of
   `0.67416`. It adds separate DSFD face boxes with scores above `0.25`.
2. **Head and pose detectors.** Cryptid adds a mask around a detected head.
   It can also use body position to estimate the head location.
3. **Optical flow.** Cryptid moves masks forward and backward across short
   gaps. It stops at shot cuts or when it cannot track the face.
4. **Background registration.** Cryptid aligns the background across frames.
   It adds a mask in a gap when face boxes on both sides agree after alignment.
5. **Shot boundaries.** Cryptid can extend a mask across gaps of up to
   3 frames near a shot boundary. It can do this with detections on 1 side.

### Tests for faces visible through narrow gaps

These additions are part of the benchmark. They are not enabled by default
in the reviewed exporter.

6. **DSFD at multiple crop sizes.** DSFD examines overlapping crops for
   partial faces. Cryptid rejects boxes cut by crop edges inside the frame.
   It repeats optical flow and background registration with the new boxes.
7. **Face detector trained on occlusions.** This detector examines the same
   crops. Cryptid adds opaque masks where the existing masks leave a gap.
   It limits the total added mask area to 12% of each frame.
8. **Detections on both sides of a gap.** If the detector finds matching
   boxes within 3 frames on each side, Cryptid estimates 1 box in the gap.
   Its area has a limit of 4% of the frame.
9. **Slit detection.** Gemini Decision 2 (GD2) checks 0.5-second video
   intervals for a face visible through a slit. Cryptid uses scores of
   `0.85` or more. Matching face boxes on at least 3 frames give the mask
   its location. The interval duration sets the time limit between the
   detection and each frame with the mask. The limit is 2.5 seconds.
   The mask stays in the same shot.

On `slit_00`, the portion of the face box visible without a mask in at least
1 frame fell from 68.84% to 0.68%. Base EgoBlur Gen2 left 100% visible across
the clip. On 3 other slit clips, GD2 did not find an interval at the set
threshold. Review each frame before export. See the
[slit benchmark](benchmarks/egoblur-gen2/gd2-proportional-slit.md) for the
test results.

## Terminology

Occlusions are classed per frame by how much of the face is visible:

- **Major occlusion**: 2-50% visible. Barely any of the face shows (a wall it peeks out
  from, a bar across most of it, the frame edge).
- **Minor occlusion**: 50-95% visible. Most of the face shows, but part is covered (an
  arm, a hand, a branch), which may be enough for a detector to miss it.

Frame-edge truncation in the pan clips counts as **major** in the recovery benchmark,
even when more than half the face remains in frame.

## Run Cryptid on AETHERFORGE

```sh
uv run python scripts/run_aetherforge.py --input /path/to/video.mp4
```

The command runs face detection on AETHERFORGE and prints the path to
`review.json`. It builds the mask proposals from the video. Review each
frame before export.

By default, Gemini Decision 2 scores a silent proxy through OpenRouter. The script uses
`OPENROUTER_API_KEY` if set, or the saved OpenRouter key from OpenCode.
It routes through Vertex and checks that OpenRouter reports shared
billing. Use an OpenRouter workspace without Google BYOK enabled.
Add `--offline` to run with local detections only.

To run the local benchmark with saved GD2 decisions:

```sh
uv run python scripts/run_aetherforge.py --demo
```

## Benchmarks

`benchmarks/egoblur-gen2/` holds EgoBlur Gen2's raw detections on every dataset, per-frame
scores (`frames.csv`), reconstruction-attack summaries and the tables (`README.md`), all
regenerated by `scripts/benchmark_report.py`. These are numbers only, so they are committed;
the datasets themselves are rebuilt locally with the build scripts.

| category | frames | not detected | more than half of visible face left sharp |
|---|---|---|---|
| major | 1878 | 77% | 77% |
| minor | 1305 | 1% | 4% |
| unoccluded | 2082 | 0% | 0% |

Minor occlusions made of flat solid shapes (`scripts/make_minor_clips.py`, data/minor-v0:
arm, hand and branch shapes covering 8-50% of the face for about a third of a second) are
detected 99.75% of the time. The few frames left mostly sharp are detected faces whose ellipse
falls short of the face's edges.

### Minor occlusions that fool EgoBlur (`scripts/search_minor.py`)

A random search over 3,175 stills (16 faces, 8 occluder families from `cryptid/occluders.py`
including eye bands, hands and lower-face covers, flat or skin-toned, 50-95% of the face visible,
30% with 10-35 px of camera motion blur). Results in `benchmarks/egoblur-gen2/minor-search/`.

- **Still frames:** 79 of 2,232 fooled (3.5%), rising from 0% at 90%+ visible to 14% at 50-60%.
  The failures concentrate on faces that were already harder to detect (head bowed, hands at the
  mouth, dark and low-contrast) but are found at 1.00 when clean. Covering the eyes almost never
  works; covering the centre or lower face does.
- **With light motion blur:** a paired control (same blur, no occluder) shows the occluder is what
  breaks detection in 21% of blurred frames. At 10-16 px, blur alone fools EgoBlur 4% of the time
  and blur plus a minor occlusion 24%. Blur alone fools it 86% of the time by 31-37 px.

## Evaluation data (faces-v0)

Built locally from the WIDER FACE validation set. WIDER FACE is CC BY-NC-ND 4.0, so the
images are not committed; rebuild them with:

```sh
mkdir -p data/raw
curl -L -o data/raw/wider_face_split.zip https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/wider_face_split.zip
curl -L -o data/raw/WIDER_val.zip https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip
uv run python scripts/build_dataset.py   # -> data/faces-v0/
uv run python scripts/preview.py         # -> data/faces-v0/previews/*.jpg
```

| split | kind | count | what it tests |
|---|---|---|---|
| clean | none | 120 | regular faces, the baseline |
| real_occluded | wider_partial / wider_heavy | 60 / 60 | real occlusion as labelled by WIDER annotators |
| synthetic | truncated | 119 | face cut by the frame edge |
| synthetic | wall | 120 | straight-edged pillar or doorframe over part of the face |
| synthetic | blob | 120 | irregular object over part of the face |
| video | peek | 8 | face peeks out from behind a doorframe twice, then hides again |
| video | pass | 8 | a bar passes in front, sometimes leaving two slivers visible |
| video | pan | 8 | the camera pushes the face off the frame edge and back |

Synthetic images reuse the clean images (`params.base`), so each occluded face has a clean
twin. Their visible fractions are drawn from 0.1, 0.2, 0.35, 0.5 and 0.7, with an emphasis
on slivers. Clips are 640x360, 30 fps, 3 s, with slight camera drift.

Every face box in `manifest.json` (and in the per-clip JSON files) is **amodal**: the full
face, even where hidden or outside the frame. Occluders are stored as polygons, and
`cryptid.geometry.visible_mask` recovers exactly which face pixels are visible, so a
method can be scored on the visible face pixels it leaves unmasked.
`visible_fraction` covers the frame edge and synthetic occluders only. For
`real_occluded` faces, WIDER's own occlusion level is in `wider_occlusion`.

## Baseline: EgoBlur Gen2

`scripts/run_egoblur.py` runs Meta's detector (on a Colab T4, about 24 s per clip) and
`scripts/render_egoblur.py` reproduces EgoBlur's blur, writes 4x slowed comparison videos
with unblurred face pixels in red, and writes `data/faces-v0/egoblur/report.md`.

Across all 24 clips, at the default camera-rgb threshold of 0.674, per frame of the target face:

| visible share of face | frames | missed (>50% of visible face left sharp) | mean share left sharp |
|---|---|---|---|
| 2-25% | 273 | 93% | 95% |
| 25-50% | 451 | 66% | 75% |
| 50-75% | 222 | 7% | 28% |
| 75-100% | 861 | 0% | 28% |

### Stitching leaked slivers (`scripts/reconstruct_leaks.py`)

Mapping every frame's unblurred face pixels onto one face template and averaging them
recovers far more than any single frame shows. Pixel values come only from EgoBlur's output;
alignment and visibility use ground truth as a stand-in for an attacker's tracking.

| clips | best single frame | stitched across the clip |
|---|---|---|
| pan (face pushed off the frame edge) | 43-64% of the face | 84-98% |
| pass (bar crossing the face) | 32-50% | 56-82% |
| peek (face out from behind a wall) | 15-35% | 17-36% |

A wall that always comes from one side only ever reveals that side of a face.
`scripts/make_multiside_clips.py` (data/peek4-v0) keeps the peek wall, faces, peek sizes
and timing, but has each face peek out four times, from the left, right, top and bottom
(edges tilted up to 15 degrees). EgoBlur misses 100% of frames below 25% visibility and 45% at
25-50%. Stitched:

| | best single frame | stitched across the clip |
|---|---|---|
| peek4 (wall from all four sides) | 34-38% of the face | **59-86%** |
| peek (wall from one side) | 15-35% | 17-36% |

The face centre stays missing: by the time a peek reaches it, enough of the face is out for
EgoBlur to blur it. Everything around the centre comes back, including the eyes in most clips.

Set aside: a moving slit instead of a wall. `scripts/make_slit_clips.py` (data/slit-v0) takes the 8 peek faces and sweeps a slit (fence,
gap in a crowd) across each face twice, at two angles: vertical then horizontal, or the two diagonals.
Each frame shows only 7-50% of the face, and EgoBlur misses 91% of frames below 25%
visibility. Stitched:

| | best single frame | stitched across the clip |
|---|---|---|
| slit (same faces as peek) | 14-40% of the face | **86-100%** |
| peek (fixed wall) | 15-35% | 17-36% |

Only a small patch at the face centre goes missing, where EgoBlur did catch the face as
the two sweeps crossed. In slit_00 EgoBlur did not blur the face once before frame 58, and the
first sweep alone gives back 100% of it.

### Fast motion (`scripts/make_speed_test.py`, data/speed-v0)

10 frames of a camera whip across a fully visible face, with motion blur from 0 to 200 px.
EgoBlur blurs the face at 0-35 px (score 0.99 or more), then drops it entirely from 50 px (score 0.18),
which leaves the whole, still recognisable face unblurred.

### Missed detections

Of the missed frames under 50% visibility, 322 had no detection at all and 224 had one
below the threshold, with scores up to 0.66. Even fully detected faces leave about a quarter
of the face sharp, because EgoBlur blurs only an ellipse inscribed in each box.
