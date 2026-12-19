# cryptid

Irreversible face removal for video that holds up under occlusion: when only part of a
face is visible, that part must still be removed.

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
