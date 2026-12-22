"""Reproduce EgoBlur Gen2's output from its saved detections."""

from pathlib import Path

import cv2
import numpy as np


def _regions(shape, boxes):
    h_img, w_img = shape
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        x1, y1 = max(0, min(x1, w_img - 1)), max(0, min(y1, h_img - 1))
        x2, y2 = max(0, min(x2, w_img)), max(0, min(y2, h_img))
        if x2 > x1 and y2 > y1:
            yield x1, y1, x2, y2


def _draw_ellipse(mask, x1, y1, x2, y2):
    cv2.ellipse(mask, (((x1 + x2) // 2, (y1 + y2) // 2), (x2 - x1, y2 - y1), 0), 255, -1)


def egoblur_mask(shape, boxes) -> np.ndarray:
    """Rasterize EgoBlur's mask without decoding or blurring the image."""
    mask = np.zeros(shape, np.uint8)
    for region in _regions(shape, boxes):
        _draw_ellipse(mask, *region)
    return mask > 0


def egoblur_blur(image: np.ndarray, boxes) -> tuple[np.ndarray, np.ndarray]:
    """Mirror of gen2.script.utils.visualize with scale_factor_detections=1.

    Returns the blurred image and the boolean mask of blurred pixels (an ellipse
    inscribed in each box, so box corners stay sharp).
    """
    fg = image.copy()
    mask = np.zeros(image.shape[:2], np.uint8)
    h_img, w_img = image.shape[:2]
    for x1, y1, x2, y2 in _regions((h_img, w_img), boxes):
        fg[y1:y2, x1:x2] = cv2.blur(fg[y1:y2, x1:x2], (h_img // 2, w_img // 2))
        _draw_ellipse(mask, x1, y1, x2, y2)
    out = np.where(mask[..., None] > 0, fg, image)
    return out, mask > 0


def read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            return frames
        frames.append(frame)
