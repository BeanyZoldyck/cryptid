"""Shot-local background registration and bounded boundary suggestions."""

import cv2
import numpy as np

from cryptid.temporal import overlap

REGISTRATION_RADIUS = 45


def _thumbnail(gray):
    return cv2.resize(gray, (48, 32), interpolation=cv2.INTER_AREA)


def _strong_cut(previous, current):
    return cv2.absdiff(previous, current).mean() > 30


def _registration(previous, current, excluded, current_excluded):
    """Map the preceding frame into the current one using background points."""
    height, width = previous.shape
    if _strong_cut(cv2.resize(previous, (48, 32)), cv2.resize(current, (48, 32))):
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


def shot_coordinates(frames, masks):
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


def register_masks(frames, anchors, masks, shape, *, radius=REGISTRATION_RADIUS, coordinates=None):
    """Propose masks only where independent anchors agree on both sides.

    Registration breaks isolate shots or untrustworthy intervals. Anchors
    come from detections, never from previously propagated masks.
    """
    if len(anchors) != len(masks) or radius < 1:
        raise ValueError("Expected matched anchors and masks and a positive registration radius")
    shots, transforms = shot_coordinates(frames, masks) if coordinates is None else coordinates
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


def registration_miss_reason(index, target_anchors, coordinates, radius=REGISTRATION_RADIUS):
    """Diagnose a known miss using annotation-matched anchors from the scorer."""
    shots, transforms = coordinates
    before = range(index - 1, max(-1, index - radius - 1), -1)
    after = range(index + 1, min(len(shots), index + radius + 1))
    if not any(target_anchors[j] for j in before) or not any(target_anchors[j] for j in after):
        return "missing target anchor"
    shot = shots[index]
    into_frame = np.linalg.inv(transforms[index])
    left = _project_neighbors(target_anchors, shots, transforms, shot, into_frame, before)
    right = _project_neighbors(target_anchors, shots, transforms, shot, into_frame, after)
    if not left or not right:
        return "registration disconnected anchors"
    if not any(overlap(a, b) >= 0.55 for a in left for b in right):
        return "registered anchors disagree"
    return "agreement without target coverage"


def _visual_shots(frames):
    """Yield intervals and whether their edges may support extrapolation."""
    start, count = 0, 0
    confirmed_start = True  # A clip edge cannot have an anchor beyond it.
    previous = None
    for index, frame in enumerate(frames):
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thumb = _thumbnail(gray)
        if previous is not None:
            a = previous.astype(float).ravel()
            b = thumb.astype(float).ravel()
            a -= a.mean()
            b -= b.mean()
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            structure_changed = norm >= 16 * a.size and np.dot(a, b) < 0.55 * norm
            luma_changed = _strong_cut(previous, thumb)
            if luma_changed or structure_changed:
                confirmed_end = luma_changed and structure_changed
                yield start, index, confirmed_start, confirmed_end
                start = index
                confirmed_start = confirmed_end
        count = index + 1
        previous = thumb
    if count:
        yield start, count, confirmed_start, True


def _extrapolate(near, far, near_index, far_index, frame_index, shape):
    a, b = np.asarray(near), np.asarray(far)
    size = a[2:] - a[:2]
    velocity = ((a[:2] + a[2:]) - (b[:2] + b[2:])) / (2 * (near_index - far_index))
    if (np.abs(velocity) > 0.20 * size).any():
        return None
    shift = velocity * (frame_index - near_index)
    margin = (0.10 + 0.04 * abs(frame_index - near_index)) * size
    left, top = np.floor(a[:2] + shift - margin).astype(int)
    right, bottom = np.ceil(a[2:] + shift + margin).astype(int)
    height, width = shape
    box = max(0, int(left)), max(0, int(top)), min(width, int(right)), min(height, int(bottom))
    return box if box[0] < box[2] and box[1] < box[3] else None


def extend_boundaries(frames, anchors, masks, shape, *, radius=3, allow_uncertain=False):
    """Suggest short one-sided extrapolations at the ends of visual shots."""
    if radius < 1 or len(anchors) != len(masks):
        raise ValueError("Expected matched anchors and masks and a positive boundary radius")
    result = [list(boxes) for boxes in masks]
    count = 0
    for start, end, confirmed_start, confirmed_end in _visual_shots(frames):
        if end > len(anchors):
            raise ValueError("More source frames than anchors")
        count = end
        for direction, confirmed in ((-1, confirmed_end), (1, confirmed_start)):
            if not confirmed and not allow_uncertain:
                continue
            edge = end - 1 if direction == -1 else start
            for offset in range(min(radius, end - start)):
                i = edge + direction * offset
                for distance in range(1, radius + 1):
                    near_index = i + direction * distance
                    if not start <= near_index < end:
                        break
                    for near in anchors[near_index]:
                        if any(overlap(near, present) >= 0.50 for present in result[i]):
                            continue
                        for history in range(1, radius + 1):
                            far_index = near_index + direction * history
                            if not start <= far_index < end:
                                break
                            far = max(anchors[far_index], key=lambda box: overlap(near, box), default=None)
                            if far is None or overlap(near, far) < 0.55:
                                continue
                            box = _extrapolate(near, far, near_index, far_index, i, shape)
                            if box is not None and not any(overlap(box, present) >= 0.50 for present in result[i]):
                                result[i].append(box)
                            break
    if count != len(anchors):
        raise ValueError("Fewer source frames than anchors")
    return result
