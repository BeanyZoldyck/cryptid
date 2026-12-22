# Frame-edge recovery, temporal padding, and spatial gating

## DSFD on pan frames missed by default EgoBlur

All pan truncation is major occlusion. These 78 of 239 pan misses were sampled
by the saved Colab L4 pass, which ran every third frame and saved proposals
down to 0.05. Recovery means a kept box centered inside the annotated target.
Exposure is averaged across the missed frames, including those with no DSFD
detection. Outside-face area is the share of frame pixels covered by masks
outside the union of all visible face annotations.

| DSFD threshold | Target recovered / 78 | ≥50% visible face masked / 78 | Mean visible face exposed | Outside-face area | Face-free crops with a box / 107 |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 6 | 6 | 95.5% | 0.176% | 6 |
| 0.25 | 9 | 9 | 92.5% | 0.181% | 6 |
| 0.20 | 10 | 10 | 91.7% | 0.205% | 8 |
| 0.10 | 13 | 13 | 89.1% | 0.253% | 18 |
| 0.05 | 25 | 25 | 77.6% | 7.432% | 73 |

Of the thresholds tried, 0.25 is the best tested choice at the original
negative-crop count. It still leaves most of the visible face exposed on the
sampled misses.

## EgoBlur: all source frames

`scripts/render_egoblur.py --temporal-pad 3` adds an opt-in bridge. It
interpolates between original boxes with at least 0.30 IoU, looking up to
three frames (100 ms at 30 fps) on each side. It does not chain interpolated
boxes. For comparison, the one-sided variant also copies nearby boxes when
a matching detection on the other side is unavailable.

| EgoBlur method | Major object misses recovered / 796 | Minor misses recovered / 3 | Major pan misses recovered / 239 | Outside-face area across clips | Unmatched boxes |
|---|---:|---:|---:|---:|---:|
| Default 0.67416 | 0 | 0 | 0 | 0.653% | 7 |
| Default + bridge | 13 | 2 | 0 | 0.681% | 49 |
| Default + bridge and one-sided holds | 214 | 3 | 48 | 0.938% | 399 |
| Global 0.25 | 137 | 3 | 42 | 1.182% | 462 |
| 0.25 in DSFD regions | 105 | 3 | 9 | 0.752% | 13 |
| 0.25 in DSFD regions + bridge | 109 | 3 | 9 | 0.783% | 59 |

Outside-face area and unmatched boxes are calculated across all 5,760 frames.
An unmatched box is one whose center is outside every visible face's
annotation; it is a proxy and may include masks that overlap a face. The
two-sided bridge filled both `arm_07` misses. The one-sided version recovered
more pan frames but blurred substantially more unrelated area.

## Gemini time gate and DSFD spatial gate

Gemini Decision 2 uses the saved native-video probabilities at 0.85 in
half-second windows. The spatial gate accepts a saved low-score EgoBlur
proposal only if it has at least 0.20 IoU with a DSFD box scoring above 0.30
on the same or adjacent frame, accommodating the stride-three DSFD sample.
Default EgoBlur detections always survive; with no qualifying DSFD box, the
spatial gate adds no detections. This is proposal filtering. Crop inference
would change the detector input and requires a fresh run; the new L4
allocation returned `Service Unavailable`.

On the two clips with saved Gemini decisions, the time gate and combined gate
both recovered all three minor misses. The combined gate brought unrelated
mask area from 1.021% to 0.950% of frame pixels and unmatched boxes from two
to zero. Those same clips also contain 14 major object misses, of which the
time gate recovered six and the combined gate recovered two.

On the 107 independently reviewed face-free crops, default EgoBlur fired on
6 (5.6%), global 0.25 on 15 (14.0%), and 0.25 filtered by DSFD 0.30 on 7
(6.5%). Exact one-sided 95% upper bounds are 10.8%, 20.8%, and 11.9%,
respectively. These stills measure spatial gating, not Gemini or temporal
padding. The clips use controlled composites, and adjacent frames are
correlated; the results do not establish a field false-positive rate.

```sh
uv run --with scipy python scripts/benchmark_temporal.py \
  --out data/temporal-review --demo arm_07 pan_06
```

See [`temporal-recovery.json`](temporal-recovery.json) for the full counts,
including mean exposure and frames where at least half the target was masked.
The [full-coverage follow-up](redaction-coverage.md) tests real occlusion stills
and measures complete masking on the moving-slit and motion-blur clips.
