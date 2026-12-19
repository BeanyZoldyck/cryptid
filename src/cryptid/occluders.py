"""Random minor occlusions of a face, generated deterministically from a seed.

A candidate is one still: the face crop with one occluder family drawn over it, in a flat
random colour or the face's own skin tone, optionally with camera motion blur. Candidates
are kept only if 50-95% of the face stays visible (a minor occlusion). The same seed always
gives the same image, so a search can run remotely and the interesting ones be rebuilt here.
"""

import math
import random

import cv2
import numpy as np

from cryptid import geometry as geo

FAMILIES = ("bar", "blob", "branches", "eyes_band", "one_eye", "both_eyes", "lower_face", "hand")
VISIBLE_RANGE = (0.5, 0.95)


def capsule(cx, cy, theta, length, thick, n=8):
    """Bar with round ends centred at (cx, cy), running along `theta` radians."""
    d = (math.cos(theta), math.sin(theta))
    r, half = thick / 2, max(length / 2 - thick / 2, 0)
    pts = []
    for end, base in ((1, -math.pi / 2), (-1, math.pi / 2)):
        ex, ey = cx + end * half * d[0], cy + end * half * d[1]
        for k in range(n + 1):
            a = theta + base + math.pi * k / n
            pts.append((ex + r * math.cos(a), ey + r * math.sin(a)))
    return pts


def ellipse(cx, cy, rx, ry, theta, n=24):
    c, s = math.cos(theta), math.sin(theta)
    return [(cx + rx * math.cos(a) * c - ry * math.sin(a) * s, cy + rx * math.cos(a) * s + ry * math.sin(a) * c)
            for a in (2 * math.pi * k / n for k in range(n))]


def default_landmarks(box):
    """Typical frontal positions when no landmark detection matched: eyes, nose, mouth corners."""
    x, y, w, h = box
    return [(x + 0.32 * w, y + 0.42 * h), (x + 0.68 * w, y + 0.42 * h), (x + 0.5 * w, y + 0.6 * h),
            (x + 0.36 * w, y + 0.78 * h), (x + 0.64 * w, y + 0.78 * h)]


def shapes(family, box, landmarks, rng):
    """Occluder polygons for one family; positions are relative to the face and its landmarks."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    (rex, rey), (lex, ley), (nx, ny), (rmx, rmy), (lmx, lmy) = landmarks
    eye_angle = math.atan2(ley - rey, lex - rex)
    eye_dist = max(math.hypot(lex - rex, ley - rey), 0.25 * w)
    if family == "bar":
        return [capsule(cx + rng.uniform(-0.4, 0.4) * w, cy + rng.uniform(-0.4, 0.4) * h,
                        rng.uniform(0, math.pi), 3 * max(w, h), rng.uniform(0.15, 0.5) * h)]
    if family == "blob":
        return [ellipse(cx + rng.uniform(-0.4, 0.4) * w, cy + rng.uniform(-0.4, 0.4) * h,
                        rng.uniform(0.2, 0.5) * w, rng.uniform(0.2, 0.5) * h, rng.uniform(0, math.pi))]
    if family == "branches":
        return [capsule(cx + rng.uniform(-0.5, 0.5) * w, cy + rng.uniform(-0.5, 0.5) * h,
                        rng.uniform(0, math.pi), 3 * max(w, h), rng.uniform(0.03, 0.08) * h)
                for _ in range(rng.randint(1, 4))]
    if family == "eyes_band":
        return [capsule((rex + lex) / 2 + rng.uniform(-0.05, 0.05) * w, (rey + ley) / 2 + rng.uniform(-0.05, 0.05) * h,
                        eye_angle + math.radians(rng.uniform(-10, 10)), rng.uniform(1.2, 2.0) * w,
                        rng.uniform(0.12, 0.3) * h)]
    if family == "one_eye":
        ex, ey = (rex, rey) if rng.random() < 0.5 else (lex, ley)
        r = rng.uniform(0.35, 0.7) * eye_dist
        return [ellipse(ex + rng.uniform(-0.1, 0.1) * r, ey + rng.uniform(-0.1, 0.1) * r, r, r * rng.uniform(0.7, 1.0),
                        rng.uniform(0, math.pi))]
    if family == "both_eyes":
        r = rng.uniform(0.3, 0.55) * eye_dist
        return [ellipse(ex, ey, r, r * rng.uniform(0.6, 0.9), eye_angle) for ex, ey in ((rex, rey), (lex, ley))]
    if family == "lower_face":
        mx, my = (rmx + lmx) / 2, (rmy + lmy) / 2
        t = rng.uniform(0, 1)  # anywhere from the mouth up to the nose
        return [ellipse(mx + t * (nx - mx), my + t * (ny - my), rng.uniform(0.3, 0.55) * w, rng.uniform(0.15, 0.3) * h,
                        eye_angle + math.radians(rng.uniform(-20, 20)))]
    if family == "hand":
        # Palm plus four fingers, pointing in a random direction, over the eyes, nose, mouth or a cheek.
        ax, ay = rng.choice([((rex + lex) / 2, (rey + ley) / 2), (nx, ny), ((rmx + lmx) / 2, (rmy + lmy) / 2),
                             (rex, (rey + rmy) / 2), (lex, (ley + lmy) / 2)])
        size = rng.uniform(0.35, 0.55) * w
        theta = rng.uniform(0, 2 * math.pi)
        d, n = (math.cos(theta), math.sin(theta)), (-math.sin(theta), math.cos(theta))
        px, py = ax - 0.6 * size * d[0], ay - 0.6 * size * d[1]
        polys = [ellipse(px, py, 0.55 * size, 0.5 * size, theta)]
        for k, length in zip((-1.5, -0.5, 0.5, 1.5), (0.9, 1.05, 1.0, 0.8)):
            fx = px + 0.22 * size * k * n[0] + 0.9 * size * d[0]
            fy = py + 0.22 * size * k * n[1] + 0.9 * size * d[1]
            polys.append(capsule(fx, fy, theta, length * size, 0.2 * size))
        return polys
    raise ValueError(family)


def skin_color(img, box):
    """Median colour of the face centre: the occluder then blends in like a hand would."""
    x, y, w, h = (int(v) for v in box)
    patch = img[y + h // 3 : y + 2 * h // 3, x + w // 4 : x + 3 * w // 4]
    return np.median(patch.reshape(-1, 3), axis=0) if patch.size else np.array([120, 140, 170])


def fill(img, polys, color_mode, box, rng):
    """Paint the occluders, flat or skin-toned with soft shading and noise."""
    H, W = img.shape[:2]
    mask = geo.rasterize(polys, W, H)
    if color_mode == "flat":
        layer = np.full_like(img, [rng.randint(20, 235) for _ in range(3)])
    else:
        base = skin_color(img, box).astype(np.float32) * rng.uniform(0.85, 1.1)
        yy, xx = np.mgrid[:H, :W]
        a = rng.uniform(0, 2 * math.pi)
        ramp = ((xx * math.cos(a) + yy * math.sin(a)) / max(W, H) - 0.5)[..., None] * 40
        noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, 4, img.shape)
        layer = np.clip(base + ramp + noise, 0, 255).astype(np.uint8)
    out = img.copy()
    out[mask] = layer[mask]
    return out


def motion_blur(img, length, angle_deg):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    rot = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle_deg, 1)
    k = cv2.warpAffine(k, rot, (length, length))
    return cv2.filter2D(img, -1, k / k.sum())


def candidate(img, box, landmarks, seed, blur_prob=0.3):
    """One minor occlusion of the face at `box`; returns (image, record) or None if none fit."""
    rng = random.Random(seed)
    family = rng.choice(FAMILIES)
    color_mode = rng.choice(("flat", "skin"))
    H, W = img.shape[:2]
    for _ in range(30):
        polys = shapes(family, box, landmarks, rng)
        visible = geo.visible_fraction(box, polys, W, H)
        if VISIBLE_RANGE[0] <= visible <= VISIBLE_RANGE[1]:
            break
    else:
        return None
    out = fill(img, polys, color_mode, box, rng)
    blur, blur_deg = 0, 0.0
    if rng.random() < blur_prob:
        blur = rng.randint(10, 35)
        blur_deg = rng.uniform(0, 180)
        out = motion_blur(out, blur, blur_deg)
    return out, {"seed": seed, "family": family, "color": color_mode, "motion_blur_px": blur,
                 "motion_blur_deg": round(blur_deg, 2),
                 "visible": round(visible, 4), "polys": [[[round(a, 1), round(b, 1)] for a, b in p] for p in polys]}
