"""Build disjoint WIDER train crops for amodal face detection under occlusion."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


def wider_records(archive, split):
    rows = iter(archive.read(f"wider_face_split/wider_face_{split}_bbx_gt.txt").decode().splitlines())
    for name in rows:
        count = int(next(rows))
        boxes = [list(map(int, next(rows).split())) for _ in range(max(count, 1))]
        yield name, boxes[:count]


def crop_face(image, target, rng, size):
    height, width = image.shape[:2]
    x, y, w, h = target[:4]
    side = max(w, h) / rng.uniform(0.15, 0.65)
    cx, cy = x + w / 2, y + h / 2
    cx += rng.uniform(-0.16, 0.16) * side
    cy += rng.uniform(-0.16, 0.16) * side
    left = max(0, min(int(cx - side / 2), x))
    top = max(0, min(int(cy - side / 2), y))
    right = min(width, max(int(cx + side / 2), x + w))
    bottom = min(height, max(int(cy + side / 2), y + h))
    scale = size / (right - left), size / (bottom - top)
    return cv2.resize(image[top:bottom, left:right], (size, size)), left, top, scale


def crop_box(box, x0, y0, scale, size):
    x, y, w, h = box[:4]
    sx, sy = scale
    l, t = max(0, round((x - x0) * sx)), max(0, round((y - y0) * sy))
    r, b = min(size, round((x + w - x0) * sx)), min(size, round((y + h - y0) * sy))
    if r - l < 4 or b - t < 4 or (r - l) * (b - t) < 0.12 * w * h * sx * sy:
        return None
    return l, t, r, b


def occlude(crop, target, rng, mode):
    """Put a full-image foreground occluder over a chosen face region."""
    height, width = crop.shape[:2]
    if mode == "clean":
        return np.ones((height, width), dtype=bool)
    x1, y1, x2, y2 = target
    y, x = np.ogrid[:height, :width]
    direction = rng.uniform(0, 2 * np.pi)
    projection = np.cos(direction) * (x - x1) / (x2 - x1) + np.sin(direction) * (y - y1) / (y2 - y1)
    values = projection[y1:y2, x1:x2]
    if mode == "edge":
        opened = projection >= np.quantile(values, 1 - rng.uniform(0.12, 0.69))
    else:
        fraction = rng.uniform(0.09, 0.36)
        start = rng.uniform(0, 1 - fraction)
        near, far = np.quantile(values, (start, start + fraction))
        opened = (projection >= near) & (projection <= far)
    color = rng.uniform(20, 235, size=(1, 1, 3))
    texture = rng.normal(0, 13, size=(8, 8, 3)) + color
    texture = cv2.resize(texture, (width, height), interpolation=cv2.INTER_LINEAR)
    crop[~opened] = np.clip(texture[~opened], 0, 255).astype(np.uint8)
    return opened


def build(args):
    if min(args.train, args.val, args.size) < 1 or args.out.exists():
        raise ValueError("Expected positive sizes and a fresh dataset directory")
    rng = np.random.default_rng(args.seed)
    args.out.mkdir()
    counts = {}
    sources = {}
    with ZipFile(args.split) as split, ZipFile(args.images) as archive:
        available = []
        for name, faces in wider_records(split, "train"):
            targets = [f for f in faces if min(f[2:4]) >= 30 and not f[7] and f[8] == 0]
            if targets:
                available.append((name, faces, targets))
        rng.shuffle(available)
        if len(available) < args.train + args.val:
            raise ValueError("Not enough disjoint WIDER training sources")
        for subset, group in (("train", available[:args.train]),
                              ("val", available[args.train:args.train + args.val])):
            for folder in ("images", "labels"):
                (args.out / folder / subset).mkdir(parents=True)
            counts[subset] = {"clean": 0, "edge": 0, "slit": 0}
            sources[subset] = []
            for i, (name, faces, targets) in enumerate(group):
                raw = archive.read(f"WIDER_train/images/{name}")
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                target = targets[rng.integers(len(targets))]
                crop, x0, y0, scale = crop_face(image, target, rng, args.size)
                region = crop_box(target, x0, y0, scale, args.size)
                mode = str(rng.choice(["clean", "edge", "slit"], p=[0.20, 0.36, 0.44]))
                if region is None:
                    raise ValueError(f"Crop lost its training face: {name}")
                open_pixels = occlude(crop, region, rng, mode)
                rows = []
                for face in faces:
                    if face[7] or min(face[2:4]) <= 0:
                        continue
                    box = crop_box(face, x0, y0, scale, args.size)
                    if box is None:
                        continue
                    l, t, r, b = box
                    if open_pixels[t:b, l:r].mean() < 0.07:
                        continue
                    numbers = ((l + r) / 2, (t + b) / 2, r - l, b - t)
                    rows.append("0 " + " ".join(f"{n / args.size:.6f}" for n in numbers))
                path = args.out / "images" / subset / f"{i:05}.jpg"
                if not cv2.imwrite(str(path), crop):
                    raise OSError(f"Could not write {path}")
                (args.out / "labels" / subset / f"{i:05}.txt").write_text("\n".join(rows) + "\n")
                sources[subset].append(name)
                counts[subset][mode] += 1
    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: face\n"
    )
    provenance = {"source_split": "WIDER train", "seed": args.seed, "counts": counts, "sources": sources}
    (args.out / "sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(counts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="WIDER_train.zip")
    parser.add_argument("split", type=Path, help="wider_face_split.zip")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=1800)
    parser.add_argument("--val", type=int, default=240)
    parser.add_argument("--size", type=int, default=416)
    parser.add_argument("--seed", type=int, default=2718)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
