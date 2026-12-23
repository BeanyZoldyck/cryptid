"""Extend stable face anchors over slit intervals identified by a video classifier."""

import math
from itertools import groupby

import cv2
import numpy as np

from cryptid.registration import visual_shots
from cryptid.temporal import overlap
from cryptid.tile_gaps import clipped_rectangle, occupied_pixels

SLIT_THRESHOLD = 0.85
PADDING_FRACTION = 1.0
MAX_PADDING_SECONDS = 2.5
AREA_FRACTION = 0.12


def _stable_tracks(anchors, start, end, budget):
    candidates = [(i, tuple(box[:4])) for i in range(start, end) for box in anchors[i]
                  if 0 < (box[2] - box[0]) * (box[3] - box[1]) <= budget]
    tracks = []
    for _, seed in candidates:
        supporting = {}
        for i, box in candidates:
            agreement = overlap(seed, box)
            if agreement >= 0.60 and agreement > supporting.get(i, (0, None))[0]:
                supporting[i] = agreement, box
        if len(supporting) < 3:
            continue
        median = tuple(np.median([box for _, box in supporting.values()], axis=0))
        tracks.append((median, tuple(supporting)))
    tracks.sort(key=lambda track: -len(track[1]))
    kept = []
    for track in tracks:
        if all(overlap(track[0], existing[0]) < 0.50 for existing in kept):
            kept.append(track)
    return kept


def slit_padding(frames, anchors, baseline, frame_scores, shape, *, fps, proportional=True):
    """Suggest persistent boxes inside classified slit intervals; never create an anchor."""
    if not len(frames) == len(anchors) == len(baseline) == len(frame_scores):
        raise ValueError("Expected matching source frames, anchors, masks and slit scores")
    if not math.isfinite(fps) or fps <= 0 or not all(0 <= score <= 1 for score in frame_scores):
        raise ValueError("Expected a positive frame rate and slit probabilities in [0, 1]")
    result = [list(boxes) for boxes in baseline]
    budget = int(shape[0] * shape[1] * AREA_FRACTION)
    spent = [0] * len(frames)
    for shot_start, shot_end, _, _ in visual_shots(frames):
        for active, indices in groupby(range(shot_start, shot_end), key=lambda i: frame_scores[i] >= SLIT_THRESHOLD):
            if not active:
                continue
            interval = list(indices)
            start, end = interval[0], interval[-1] + 1
            radius = (min(math.ceil(fps * MAX_PADDING_SECONDS), math.ceil(PADDING_FRACTION * len(interval)))
                      if proportional else 3)
            edge = radius // 2 if proportional else radius
            start, end = max(shot_start, start - edge), min(shot_end, end + edge)
            tracks = _stable_tracks(anchors, max(shot_start, start - radius), min(shot_end, end + radius), budget)
            if not tracks:
                continue
            thumbnails = [cv2.resize(frame, (48, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
                          for frame in frames[shot_start:shot_end]]
            for i in range(start, end):
                for (x1, y1, x2, y2), observations in tracks:
                    closest = min(observations, key=lambda j: abs(j - i))
                    if abs(closest - i) > radius:
                        continue
                    if np.abs(thumbnails[i - shot_start] - thumbnails[closest - shot_start]).mean() > 12:
                        continue
                    w, h = x2 - x1, y2 - y1
                    rect = clipped_rectangle((x1 - .18 * w, y1 - .22 * h, x2 + .18 * w, y2 + .35 * h), shape)
                    left, top, right, bottom = rect
                    if right <= left or bottom <= top:
                        continue
                    added = (right - left) * (bottom - top) - occupied_pixels(rect, result[i])
                    if 0 < added <= budget - spent[i]:
                        result[i].append(rect)
                        spent[i] += added
    return result
