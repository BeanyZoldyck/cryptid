"""Conservative head candidates from independent COCO person pose landmarks."""

import numpy as np

from cryptid.temporal import overlap


def _oriented_box(center, across, up, half_width, half_height, shape):
    extent = np.abs(across) * half_width + np.abs(up) * half_height
    left, top = np.floor(center - extent).astype(int)
    right, bottom = np.ceil(center + extent).astype(int)
    height, width = shape
    box = (max(0, int(left)), max(0, int(top)), min(width, int(right)), min(height, int(bottom)))
    return box if box[0] < box[2] and box[1] < box[3] else None


def head_from_pose(keypoints, person_score, shape):
    """Estimate an image-space head box without requiring a face detection."""
    points = np.asarray(keypoints, dtype=float)
    if points.shape != (17, 3) or not np.isfinite(points).all() or not person_score >= 0.35:
        return None
    for indices, above, width, height in (
        ((3, 4), 0.05, 0.66, 0.83),  # Ears, with a small center offset above their midpoint.
        ((1, 2), -0.55, 1.48, 1.85),  # Eyes sit above the face center.
        ((5, 6), 0.48, 0.39, 0.48),  # Shoulders can be visible even when the head is hidden.
    ):
        pair = points[list(indices)]
        if np.min(pair[:, 2]) < 0.45:
            continue
        delta = pair[1, :2] - pair[0, :2]
        distance = np.linalg.norm(delta)
        if distance < (12 if indices == (5, 6) else 5):
            continue
        across = delta / distance
        up = np.array([across[1], -across[0]])
        midpoint = pair[:, :2].mean(axis=0)
        if indices == (5, 6) and np.min(points[11:13, 2]) >= 0.45:
            torso_up = midpoint - points[11:13, :2].mean(axis=0)
            if np.dot(up, torso_up) < 0:
                up = -up
        elif up[1] > 0:
            up = -up
        center = midpoint + above * distance * up
        return _oriented_box(center, across, up, width * distance, height * distance, shape)
    return None


def add_pose_masks(masks, proposals, shape, *, distinct=False):
    """Add pose-derived rectangles for review, not auto-approval."""
    result = [list(boxes) for boxes in masks]
    height, width = shape
    for index, regions in proposals.items():
        if type(index) is not int or not 0 <= index < len(result):
            raise ValueError("Pose frame index outside the source")
        for region in regions:
            if (len(region) != 4 or any(type(value) is not int for value in region)
                    or not (0 <= region[0] < region[2] <= width and 0 <= region[1] < region[3] <= height)):
                raise ValueError("Expected integer, in-frame XYXY pose rectangles")
            if distinct and any(overlap(region, present) >= 0.25 for present in result[index]):
                continue
            box = tuple(region)
            if box not in result[index]:
                result[index].append(box)
    return result
