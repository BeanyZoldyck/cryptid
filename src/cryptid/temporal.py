"""Short offline padding and spatial filtering for face boxes."""

from collections.abc import Sequence


def overlap(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union for XYXY boxes."""
    area_a = max(a[2] - a[0], 0) * max(a[3] - a[1], 0)
    area_b = max(b[2] - b[0], 0) * max(b[3] - b[1], 0)
    width = max(min(a[2], b[2]) - max(a[0], b[0]), 0)
    height = max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    shared = width * height
    return shared / (area_a + area_b - shared) if shared else 0.0


def pad_boxes(frames, radius: int = 3, match_iou: float = 0.3, *, extend: bool = False):
    """Interpolate overlapping boxes within radius on both sides, without chaining.

    With extend=True, also fill from the closest original one-sided boxes.
    """
    if radius < 0:
        raise ValueError("radius must be non-negative")
    padded = []
    for i, current in enumerate(frames):
        boxes = list(current)
        before = [(j, box) for j in range(i - 1, max(-1, i - radius - 1), -1) for box in frames[j]]
        after = [(j, box) for j in range(i + 1, min(len(frames), i + radius + 1)) for box in frames[j]]
        for prior, a in before:
            if any(overlap(a, box) >= match_iou for box in boxes):
                continue
            future = next(((j, b) for j, b in after if overlap(a, b) >= match_iou), None)
            if future is None:
                continue
            j, b = future
            t = (i - prior) / (j - prior)
            estimate = tuple(x + t * (y - x) for x, y in zip(a[:4], b[:4]))
            if not any(overlap(estimate, box) >= match_iou for box in boxes):
                boxes.append(estimate)
        if extend:
            for _, box in sorted(before + after, key=lambda candidate: abs(i - candidate[0])):
                if not any(overlap(box, present) >= match_iou for present in boxes):
                    boxes.append(tuple(box[:4]))
        padded.append(boxes)
    return padded


def select_boxes(proposals, default: float, lower: float, regions=None, min_iou: float = 0.2):
    """Keep normal detections; admit lower scores only in a supplied region or a global pass."""
    return [
        tuple(box[:4])
        for box in proposals
        if box[4] > default or (
            box[4] > lower and (regions is None or any(overlap(box, roi) >= min_iou for roi in regions))
        )
    ]
