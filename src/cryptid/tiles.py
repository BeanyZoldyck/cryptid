"""Map overlapping, enlarged detector crops back to source-frame coordinates."""

import math

import numpy as np

from cryptid.temporal import overlap


def tile_rectangles(shape):
    """Yield two groups of equal-sized overlapping windows."""
    height, width = shape
    for fraction, divisions in ((0.67, 2), (0.42, 3)):
        tw, th = max(1, round(fraction * width)), max(1, round(fraction * height))
        xs = sorted({round((width - tw) * i / (divisions - 1)) for i in range(divisions)})
        ys = sorted({round((height - th) * i / (divisions - 1)) for i in range(divisions)})
        yield fraction, [(x, y, x + tw, y + th) for y in ys for x in xs]


def map_box(box, tile, shape):
    """Remap a detection, excluding detections clipped at an artificial seam."""
    x1, y1, x2, y2, score = map(float, box)
    height, width = shape
    left, top, right, bottom = tile
    tw, th = right - left, bottom - top
    if not all(map(math.isfinite, (x1, y1, x2, y2, score))):
        return None
    if not (0 <= x1 < x2 <= tw + 0.001 and 0 <= y1 < y2 <= th + 0.001):
        return None
    if ((left and x1 < 2) or (top and y1 < 2)
            or (right < width and x2 > tw - 2) or (bottom < height and y2 > th - 2)):
        return None
    return x1 + left, y1 + top, min(x2 + left, right), min(y2 + top, bottom), score


def tiled_detections(frame, predict):
    """Run a batched RGB detector on each scale and deduplicate source boxes."""
    shape = frame.shape[:2]
    proposals = []
    for fraction, tiles in tile_rectangles(shape):
        for start in range(0, len(tiles), 4):
            batch = tiles[start:start + 4]
            images = np.stack([frame[y1:y2, x1:x2] for x1, y1, x2, y2 in batch])
            for tile, boxes in zip(batch, predict(images, 1 / fraction), strict=True):
                for box in boxes:
                    mapped = map_box(box, tile, shape)
                    if mapped is not None:
                        proposals.append(mapped)
    kept = []
    for proposal in sorted(proposals, key=lambda box: -box[4]):
        if not any(overlap(proposal, other) >= 0.35 for other in kept):
            kept.append(proposal)
    return kept


def _covered(box, original):
    x1, y1, x2, y2 = box
    left, top, right, bottom = original
    intersection = max(0, min(x2, right) - max(x1, left)) * max(0, min(y2, bottom) - max(y1, top))
    area = (x2 - x1) * (y2 - y1)
    return overlap(box, original) >= 0.25 or intersection >= 0.80 * area


def add_tiled_anchors(anchors, predictions):
    """Add distinct tiled detections at the standard DSFD 0.25 cutoff."""
    result = [list(boxes) for boxes in anchors]
    for i, proposals in predictions.items():
        if type(i) is not int or not 0 <= i < len(anchors):
            raise ValueError("Tiled frame index outside the source")
        for x1, y1, x2, y2, score in proposals:
            if not all(map(math.isfinite, (x1, y1, x2, y2, score))) or not (x1 < x2 and y1 < y2):
                raise ValueError("Invalid tiled detection")
            box = (x1, y1, x2, y2)
            if score > 0.25 and not any(_covered(box, existing) for existing in result[i]):
                result[i].append(box)
    return result


def confirmed_tile_anchors(new, original):
    """Keep a tile proposal only with a spatially matching adjacent detection."""
    confirmed = []
    for i, frame in enumerate(new):
        nearby = [box for j in (i - 1, i + 1) if 0 <= j < len(new)
                  for box in (*new[j], *original[j])]
        confirmed.append([box for box in frame if any(overlap(box, neighbor) >= 0.35 for neighbor in nearby)])
    return confirmed
