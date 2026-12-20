# Native-video gate for minor occlusion

`scripts/benchmark_video_gate.py` tested the ten existing clips with any minor frame
marked undetected or mostly exposed. Gemini Decision 2 received a 320×180 MP4 proxy of
each clip and answered one face-presence question per half-second. A probability of
0.90 or higher enabled the lower EgoBlur threshold. These are queried time bins;
they are not frame-level timestamps. Gemini opened 41 of 60 bins.

EgoBlur's original-resolution proposals were already saved with NMS 0.5 and a
score floor of 0.05. Re-filtering those proposals gives the same result as changing
the CLI score threshold after NMS, within that floor. Ground truth was used for
scoring only. An undetected frame has no accepted box centred in the annotated
target face. A mostly exposed frame has more than half of the visible target
face box outside the blur mask. Unmatched boxes are counted across all 900 frames;
they are a proxy for extra masking, not verified false positives.

| EgoBlur threshold | Undetected / 275 minor frames | Mostly exposed / 275 | Unmatched boxes |
|---|---:|---:|---:|
| Default 0.67416 | 11 | 49 | 0 |
| Gemini-gated 0.50 | 7 | 45 | 0 |
| Global 0.50 | 5 | 43 | 0 |
| Gemini-gated 0.30 | 7 | 45 | 2 |
| Global 0.30 | 2 | 40 | 2 |
| Gemini-gated 0.10 | 6 | 41 | 77 |
| Global 0.10 | 1 | 36 | 80 |
| Gemini-gated 0.05 | 6 | 36 | 106 |
| Global 0.05 | 0 | 30 | 110 |

In `arm_07`, the two missing frames occur at 0.70 and 0.73 s. Their bin
had a face-presence score of 0.9604, and lowering the threshold restored both
detections. In `pass_06`, the gate caught the bin containing the miss at 1.17 s.
In `pan_06`, only 0.00–0.50 s passed the gate, leaving three later misses that the
global 0.30 setting recovered. At 0.30 the gate did not reduce unmatched boxes.
The clips were selected for known failures, so these counts do not estimate
performance on general footage or on no-face segments.

The separate minor-occlusion stills have no time axis. As a threshold-only comparison,
0.30 retained a centred proposal in 39 of the 79 sharp misses and 71 of the 197 paired
cases where adding an occluder caused a miss under motion blur.
