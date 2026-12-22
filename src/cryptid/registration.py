"""Shot-local background registration for two-sided mask suggestions."""

import cv2
import numpy as np

from cryptid.temporal import overlap


def _registration(previous, current, excluded, current_excluded):
    """Map the preceding frame into the current one using background points."""
    height, width = previous.shape
    if cv2.absdiff(cv2.resize(previous, (48, 32)), cv2.resize(current, (48, 32))).mean() > 30:
        return None
    points = cv2.goodFeaturesToTrack(previous, 280, 0.012, 5, mask=excluded)
    if points is None or len(points) < 12:
        return None
    moved, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if moved is None:
        return None
    returned, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None)
    if returned is None:
        return None
    good = (forward.ravel() != 0) & (backward.ravel() != 0)
    good &= np.linalg.norm((points - returned).reshape(-1, 2), axis=1) <= 1.5
    mx, my = moved.reshape(-1, 2).T
    good &= (mx >= 0) & (mx < width) & (my >= 0) & (my < height)
    destination = moved.reshape(-1, 2)[good]
    origin = points.reshape(-1, 2)[good]
    x, y = destination.T
    on_background = current_excluded[y.astype(int), x.astype(int)] != 0
    origin, destination = origin[on_background], destination[on_background]
    if len(origin) < 12:
        return None
    affine, inliers = cv2.estimateAffinePartial2D(origin, destination, method=cv2.RANSAC,
                                                 ransacReprojThreshold=2.0)
    if affine is None or not np.isfinite(affine).all():
        return None
    trusted = origin[inliers.ravel() != 0]
    if len(trusted) < 12 or len(trusted) < 0.60 * len(origin):
        return None
    if (np.ptp(trusted, axis=0) < (0.22 * width, 0.22 * height)).any():
        return None
    cells = np.floor(trusted / (width / 4, height / 4)).astype(int)
    if len(np.unique(cells, axis=0)) < 4:
        return None
    scale = np.hypot(affine[0, 0], affine[1, 0])
    angle = np.arctan2(affine[1, 0], affine[0, 0])
    if not 0.88 <= scale <= 1.12 or abs(angle) > 0.14 or np.linalg.norm(affine[:, 2]) > 0.25 * width:
        return None
    return np.vstack((affine, (0, 0, 1)))


def _background(frame, masks):
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    ratio = min(1.0, 480 / max(height, width))
    resized = cv2.resize(gray, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_AREA)
    sy, sx = resized.shape[0] / height, resized.shape[1] / width
    allowed = np.full(resized.shape, 255, np.uint8)
    for x1, y1, x2, y2 in masks:
        # Exclude the mask and a halo so feature windows do not sample faces.
        left, top = max(0, int(x1 * sx) - 6), max(0, int(y1 * sy) - 6)
        right, bottom = min(resized.shape[1], int(x2 * sx) + 7), min(resized.shape[0], int(y2 * sy) + 7)
        allowed[top:bottom, left:right] = 0
    return resized, allowed, np.diag((sx, sy, 1))


def _shot_coordinates(frames, masks):
    shots, transforms = [], []
    shot = 0
    previous = previous_allowed = None
    transform = np.eye(3)
    for frame, blocked in zip(frames, masks, strict=True):
        current, allowed, scale = _background(frame, blocked)
        if previous is not None:
            link = _registration(previous, current, previous_allowed, allowed)
            if link is None:
                shot += 1
                transform = np.eye(3)
            else:
                transform = transform @ np.linalg.inv(scale) @ np.linalg.solve(link, scale)
        shots.append(shot)
        transforms.append(transform)
        previous, previous_allowed = current, allowed
    return shots, transforms


def _warp(box, transform):
    left, top, right, bottom = box
    corners = np.array([(left, top, 1), (right, top, 1), (left, bottom, 1), (right, bottom, 1)])
    mapped = (corners @ transform.T)[:, :2]
    return (*mapped.min(axis=0), *mapped.max(axis=0))


def _project_neighbors(anchors, shots, transforms, shot, into_frame, indices):
    projected = []
    for j in indices:
        if shots[j] != shot:
            break
        if anchors[j]:
            mapping = into_frame @ transforms[j]
            projected.extend(_warp(box, mapping) for box in anchors[j])
    return projected


def register_masks(frames, anchors, masks, shape, *, radius=45):
    """Propose masks only where independent anchors agree on both sides.

    Registration breaks isolate shots or untrustworthy intervals. Anchors
    come from detections, never from previously propagated masks.
    """
    if len(anchors) != len(masks) or radius < 1:
        raise ValueError("Expected matched anchors and masks and a positive registration radius")
    shots, transforms = _shot_coordinates(frames, masks)
    result = [list(boxes) for boxes in masks]
    height, width = shape
    for i, (shot, transform, current) in enumerate(zip(shots, transforms, result, strict=True)):
        into_frame = np.linalg.inv(transform)
        before = _project_neighbors(anchors, shots, transforms, shot, into_frame,
                                    range(i - 1, max(-1, i - radius - 1), -1))
        after = _project_neighbors(anchors, shots, transforms, shot, into_frame,
                                   range(i + 1, min(len(shots), i + radius + 1)))
        if not after:
            continue
        for prior in before:
            if any(overlap(prior, present) >= 0.65 for present in current):
                continue
            later = next((box for box in after if overlap(prior, box) >= 0.55), None)
            if later is None:
                continue
            x1, y1 = min(prior[0], later[0]), min(prior[1], later[1])
            x2, y2 = max(prior[2], later[2]), max(prior[3], later[3])
            dx, dy = (x2 - x1) * 0.12, (y2 - y1) * 0.12
            rect = (max(0, int(np.floor(x1 - dx))), max(0, int(np.floor(y1 - dy))),
                    min(width, int(np.ceil(x2 + dx))), min(height, int(np.ceil(y2 + dy))))
            if rect[0] < rect[2] and rect[1] < rect[3] and not any(
                overlap(rect, present) >= 0.65 for present in current
            ):
                current.append(rect)
    return result
