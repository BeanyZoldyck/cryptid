"""Visibility geometry shared by the dataset builder and the evaluator.

Boxes are amodal (the full face extent, even where hidden or outside the frame).
Occluders are polygons in the same pixel coordinates.
"""

import cv2
import numpy as np

Box = tuple[float, float, float, float]  # x, y, w, h
Polygon = list[tuple[float, float]]


def visible_mask(box: Box, occluders: list[Polygon], width: int, height: int) -> np.ndarray:
    """Boolean mask over the box's own pixel grid: True where the face is in frame and unoccluded."""
    x0, y0 = int(np.floor(box[0])), int(np.floor(box[1]))
    x1, y1 = int(np.ceil(box[0] + box[2])), int(np.ceil(box[1] + box[3]))
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    fx0, fy0 = max(0, -x0), max(0, -y0)
    fx1, fy1 = min(x1 - x0, width - x0), min(y1 - y0, height - y0)
    if fx1 > fx0 and fy1 > fy0:
        mask[fy0:fy1, fx0:fx1] = 1
    for poly in occluders:
        pts = np.round(np.asarray(poly, np.float64) - (x0, y0)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 0)
    return mask.astype(bool)


def visible_mask_frame(box: Box, occluders: list[Polygon], width: int, height: int) -> np.ndarray:
    """Like visible_mask, but placed on the full width x height frame."""
    local = visible_mask(box, occluders, width, height)
    x0, y0 = int(np.floor(box[0])), int(np.floor(box[1]))
    frame = np.zeros((height, width), bool)
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + local.shape[1], width), min(y0 + local.shape[0], height)
    if fx1 > fx0 and fy1 > fy0:
        frame[fy0:fy1, fx0:fx1] = local[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0]
    return frame


def visible_fraction(box: Box, occluders: list[Polygon], width: int, height: int) -> float:
    mask = visible_mask(box, occluders, width, height)
    return float(mask.mean()) if mask.size else 0.0


def rasterize(polygons: list[Polygon], width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), np.uint8)
    for poly in polygons:
        cv2.fillPoly(mask, [np.round(np.asarray(poly)).astype(np.int32)], 1)
    return mask.astype(bool)


def transform_box(box: Box, scale: float, tx: float, ty: float) -> Box:
    """Apply x' = scale * x + t (uniform scale plus translation keeps boxes axis-aligned)."""
    return (box[0] * scale + tx, box[1] * scale + ty, box[2] * scale, box[3] * scale)


def transform_polygon(poly: Polygon, scale: float, tx: float, ty: float) -> Polygon:
    return [(x * scale + tx, y * scale + ty) for x, y in poly]
