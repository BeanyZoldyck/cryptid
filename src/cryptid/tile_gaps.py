"""Conservative gap-only review suggestions backed by two tiled detectors."""

import math

import numpy as np

from cryptid.registration import visual_shots
from cryptid.temporal import overlap

BRACKET_RADIUS = 2
FRAME_BUDGET = 0.12
ANCHOR_MARGIN = 0.12
PARTIAL_RADIUS = 3
PARTIAL_BUDGET = 0.04


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def clipped_rectangle(box, shape):
    left, top, right, bottom = box
    height, width = shape
    return (max(0, math.floor(left)), max(0, math.floor(top)),
            min(width, math.ceil(right)), min(height, math.ceil(bottom)))


def occupied_pixels(box, masks):
    x1, y1, x2, y2 = box
    coverage = np.zeros((y2 - y1, x2 - x1), dtype=bool)
    for left, top, right, bottom in masks:
        ox1, oy1 = max(x1, left), max(y1, top)
        ox2, oy2 = min(x2, right), min(y2, bottom)
        if ox1 < ox2 and oy1 < oy2:
            coverage[oy1 - y1:oy2 - y1, ox1 - x1:ox2 - x1] = True
    return int(coverage.sum())


def _gap(box, masks, shape):
    rect = clipped_rectangle(box, shape)
    area = _area(rect) if rect[0] < rect[2] and rect[1] < rect[3] else 0
    return bool(area and occupied_pixels(rect, masks) <= 0.05 * area)


def probe_frames(dsfd, masks, shape):
    """Select independent inference without reading annotations."""
    return [i for i, boxes in sorted(dsfd.items()) if any(
        b[4] > 0.10 and _gap(b[:4], masks[i], shape) for b in boxes
    )]


def _corroborated(dsfd, ego):
    seeds = []
    for primary in sorted(dsfd, key=lambda box: -box[4]):
        support = max(
            (b for b in ego if b[4] > 0.10 and max(primary[4], b[4]) > 0.25),
            key=lambda b: overlap(primary, b), default=None,
        )
        if primary[4] <= 0.10 or support is None or overlap(primary, support) < 0.35:
            continue
        box = tuple(min((primary, support), key=_area)[:4])
        if not any(overlap(box, b) >= 0.35 for b in seeds):
            seeds.append(box)
    return seeds


def _between(left, right, position):
    center = [(a + b) / 2 for a, b in ((left[0], left[2]), (left[1], left[3]))]
    destination = [(a + b) / 2 for a, b in ((right[0], right[2]), (right[1], right[3]))]
    cx, cy = [a + position * (b - a) for a, b in zip(center, destination, strict=True)]
    dx = min(left[2] - left[0], right[2] - right[0]) / 2
    dy = min(left[3] - left[1], right[3] - right[1]) / 2
    return cx - dx, cy - dy, cx + dx, cy + dy


def _add(box, baseline, additions, shape, remaining):
    if not _gap(box, baseline, shape):
        return remaining
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * ANCHOR_MARGIN, (y2 - y1) * ANCHOR_MARGIN
    grown = clipped_rectangle((x1 - dx, y1 - dy, x2 + dx, y2 + dy), shape)
    area = _area(grown)
    if 0 < area <= remaining and not any(overlap(grown, b) >= 0.35 for b in additions):
        additions.append(grown)
        return remaining - area
    return remaining


def gap_tile_masks(images, baseline, dsfd, ego, shape, *, propagate=True):
    """Fill local mask gaps with corroborated anchors and a strict area budget."""
    if len(images) != len(baseline):
        raise ValueError("Expected one set of baseline masks per source frame")
    seeds = [_corroborated(dsfd.get(i, ()), ego.get(i, ())) for i in range(len(baseline))]
    result = [list(boxes) for boxes in baseline]
    for start, end, _, _ in visual_shots(images):
        for i in range(start, end):
            added = []
            remaining = int(shape[0] * shape[1] * FRAME_BUDGET)
            for box in seeds[i]:
                remaining = _add(box, baseline[i], added, shape, remaining)
            if propagate:
                for left in range(i - 1, max(start - 1, i - BRACKET_RADIUS - 1), -1):
                    for a in seeds[left]:
                        for right in range(i + 1, min(end, i + BRACKET_RADIUS + 1)):
                            for b in seeds[right]:
                                if overlap(a, b) >= 0.50:
                                    box = _between(a, b, (i - left) / (right - left))
                                    remaining = _add(box, baseline[i], added, shape, remaining)
            result[i].extend(added)
    return result


def direct_gap_masks(baseline, proposals, shape, *, threshold):
    """Add high-scoring single-frame proposals under the same spatial and area limits."""
    result = [list(boxes) for boxes in baseline]
    for i, boxes in proposals.items():
        added = []
        remaining = int(shape[0] * shape[1] * FRAME_BUDGET)
        for box in sorted(boxes, key=lambda candidate: -candidate[4]):
            if box[4] > threshold:
                remaining = _add(box[:4], baseline[i], added, shape, remaining)
        result[i].extend(added)
    return result


def bracketed_partial_masks(images, baseline, proposals, shape):
    """Suggest one tight box per gap using two nearby detections in the same shot."""
    if len(images) != len(baseline):
        raise ValueError("Expected one set of baseline masks per source frame")
    result = [list(boxes) for boxes in baseline]
    anchors = {i: [box for box in boxes if box[4] > 0.25] for i, boxes in proposals.items()}
    budget = int(shape[0] * shape[1] * PARTIAL_BUDGET)
    for start, end, _, _ in visual_shots(images):
        for i in range(start + 1, end - 1):
            left = range(max(start, i - PARTIAL_RADIUS), i)
            right = range(i + 1, min(end, i + PARTIAL_RADIUS + 1))
            best = None
            for left_index in left:
                for right_index in right:
                    span = right_index - left_index
                    position = (i - left_index) / span
                    for first in anchors.get(left_index, ()):
                        for last in anchors.get(right_index, ()):
                            agreement = overlap(first, last)
                            if agreement < 0.50:
                                continue
                            box = _between(first, last, position)
                            rect = clipped_rectangle(box, shape)
                            if not (0 < _area(rect) <= budget and _gap(rect, baseline[i], shape)):
                                continue
                            rank = (-span, min(first[4], last[4]), agreement)
                            if best is None or rank > best[0]:
                                best = rank, rect
            if best is not None:
                result[i].append(best[1])
    return result
