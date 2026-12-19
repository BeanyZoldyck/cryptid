"""Reproduce EgoBlur Gen2's output from its saved detections."""

from pathlib import Path

import cv2
import numpy as np


def egoblur_blur(image: np.ndarray, boxes) -> tuple[np.ndarray, np.ndarray]:
    """Mirror of gen2.script.utils.visualize with scale_factor_detections=1.

    Returns the blurred image and the boolean mask of blurred pixels (an ellipse
    inscribed in each box, so box corners stay sharp).
    """
    fg = image.copy()
    mask = np.zeros(image.shape[:2], np.uint8)
    h_img, w_img = image.shape[:2]
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        x1, y1 = max(0, min(x1, w_img - 1)), max(0, min(y1, h_img - 1))
        x2, y2 = max(0, min(x2, w_img)), max(0, min(y2, h_img))
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        fg[y1:y2, x1:x2] = cv2.blur(fg[y1:y2, x1:x2], (h_img // 2, w_img // 2))
        cv2.ellipse(mask, (((x1 + x2) // 2, (y1 + y2) // 2), (w, h), 0), 255, -1)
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
