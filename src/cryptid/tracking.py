"""Offline face mask proposals. Tracking is advisory, never approval."""

import cv2
import numpy as np

from cryptid.temporal import overlap, select_boxes


def detection_anchors(detection, secondary=None, heads=None):
    """Prefer face anchors; add DSFD 0.25 and head 0.35 anchors where distinct."""
    threshold = detection["default_threshold"]
    anchors = [select_boxes(boxes, threshold, threshold) for boxes in detection["frames"]]
    for predictions, cutoff in ((secondary, 0.25), (heads, 0.35)):
        for index, proposals in (predictions or {}).items():
            if type(index) is not int or not 0 <= index < len(anchors):
                raise ValueError("Auxiliary detection frame index outside the source")
            for box in select_boxes(proposals, cutoff, cutoff):
                if not any(overlap(box, anchor) >= 0.25 for anchor in anchors[index]):
                    anchors[index].append(box)
    return anchors


def _features(image, box):
    height, width = image.shape
    left, top, right, bottom = box
    dx, dy = 0.12 * (right - left), 0.12 * (bottom - top)
    x1, y1 = max(0, int(left + dx)), max(0, int(top + dy))
    x2, y2 = min(width, int(right - dx)), min(height, int(bottom - dy))
    if x2 - x1 < 6 or y2 - y1 < 6:
        return None
    points = cv2.goodFeaturesToTrack(image[y1:y2, x1:x2], 28, 0.015, 4)
    if points is None or len(points) < 5:
        return None
    return points + np.array([x1, y1], dtype=np.float32)


def _move(previous, current, points, box):
    next_points, found, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if next_points is None:
        return None
    returned, back, _ = cv2.calcOpticalFlowPyrLK(current, previous, next_points, None)
    if returned is None:
        return None
    good = (found.ravel() != 0) & (back.ravel() != 0)
    good &= np.linalg.norm((points - returned).reshape(-1, 2), axis=1) <= 1.5
    if good.sum() < 5:
        return None
    delta = (next_points[good] - points[good]).reshape(-1, 2)
    displacement = np.median(delta, axis=0)
    consistent = np.linalg.norm(delta - displacement, axis=1) <= 3
    if consistent.sum() < 5 or consistent.mean() < 0.65:
        return None
    dx, dy = map(float, displacement)
    left, top, right, bottom = box
    height, width = current.shape
    moved = (left + dx, top + dy, right + dx, bottom + dy)
    if min(moved[2], width) <= max(moved[0], 0) or min(moved[3], height) <= max(moved[1], 0):
        return None
    return moved, next_points[good][consistent]


def _propagate(images, anchors, shot_breaks, limit, output):
    tracks = []
    for index, (image, boxes, shot_break) in enumerate(zip(images, anchors, shot_breaks, strict=True)):
        continued = []
        if index and not shot_break:
            for box, points, age in tracks:
                if age >= limit:
                    continue
                estimate = _move(images[index - 1], image, points, box)
                if estimate is None:
                    continue
                moved, next_points = estimate
                if not any(overlap(moved, anchor) >= 0.25 for anchor in boxes):
                    margin = 0.10 + 0.01 * (age + 1)
                    output[index].append((moved, margin))
                    continued.append((moved, next_points, age + 1))
        tracks = continued
        for box in boxes:
            points = _features(image, box)
            if points is not None:
                tracks.append((box, points, 0))


def _padded_rectangle(box, margin, shape):
    left, top, right, bottom = box
    height, width = shape
    dx, dy = (right - left) * margin, (bottom - top) * margin
    return (
        max(0, int(np.floor(left - dx))), max(0, int(np.floor(top - dy))),
        min(width, int(np.ceil(right + dx))), min(height, int(np.ceil(bottom + dy))),
    )


def add_whole_head_masks(masks, heads, shape):
    """Add a conservative envelope around direct head detections."""
    result = [list(boxes) for boxes in masks]
    for index, proposals in heads.items():
        for box in select_boxes(proposals, 0.35, 0.35):
            rect = _padded_rectangle(box, 0.12, shape)
            if rect[0] < rect[2] and rect[1] < rect[3] and rect not in result[index]:
                result[index].append(rect)
    return result


def track_masks(frames, anchors, *, max_gap=15):
    """Return XYXY mask proposals from anchors and bounded bidirectional flow.

    Proposals from both directions are retained when they disagree. Adjacent
    scene changes and unreliable flow terminate tracks; a proposal is not
    evidence that every visible face was found.
    """
    if max_gap < 0 or len(frames) != len(anchors):
        raise ValueError("Expected matching frame/anchor counts and a nonnegative tracking gap")
    if not frames:
        return []
    images = [frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]
    thumbnails = [cv2.resize(image, (48, 32), interpolation=cv2.INTER_AREA) for image in images]
    cuts = [float(cv2.absdiff(a, b).mean()) > 28 for a, b in zip(thumbnails, thumbnails[1:])]
    output = [[(box, 0.10) for box in boxes] for boxes in anchors]
    _propagate(images, anchors, [True, *cuts], max_gap, output)
    _propagate(images[::-1], anchors[::-1], [True, *cuts[::-1]], max_gap, output[::-1])
    regions = []
    for proposals in output:
        rectangles = []
        for box, margin in proposals:
            rectangle = _padded_rectangle(box, margin, images[0].shape)
            if rectangle[0] < rectangle[2] and rectangle[1] < rectangle[3]:
                rectangles.append(rectangle)
        regions.append(list(dict.fromkeys(rectangles)))
    return regions
