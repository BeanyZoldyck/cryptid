"""Compare recall, visible-face coverage, and negative-image false-positive rates."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from scipy.stats import beta

from cryptid.geometry import visible_mask_frame

DATASETS = ("faces-v0", "peek4-v0", "minor-v0")
THRESHOLDS = (0.67416, 0.50, 0.30, 0.10, 0.05)


def load_targets(root, stride):
    targets = {}
    for dataset in DATASETS:
        folder = root / dataset
        manifest = json.loads((folder / "manifest.json").read_text())
        for clip in manifest["videos"]:
            name = Path(clip["file"]).stem
            annotations = json.loads((folder / clip["annotations"]).read_text())["frames"]
            for i in range(0, len(annotations), stride):
                frame = annotations[i]
                face = next((f for f in frame["faces"] if f["target"] and not f["invalid"]), None)
                if face is None or face["visible_fraction"] < 0.02:
                    continue
                visibility = face["visible_fraction"]
                if visibility >= 0.95:
                    continue
                kind = "minor" if visibility >= 0.5 else ("major-edge" if clip["kind"] == "pan" else "major-object")
                width, height = clip["width"], clip["height"]
                visible = visible_mask_frame(face["box"], frame["occluders"], width, height)
                if visible.any():
                    targets[(dataset, name, i)] = (kind, face["box"], visible)
    return targets


def coverage(boxes, visible):
    h, w = visible.shape
    mask = np.zeros_like(visible, dtype=np.uint8)
    for a, b, c, d, _ in boxes:
        x1, y1 = max(0, min(int(a), w - 1)), max(0, min(int(b), h - 1))
        x2, y2 = max(0, min(int(c), w)), max(0, min(int(d), h))
        if x2 > x1 and y2 > y1:
            cv2.ellipse(mask, (((x1 + x2) // 2, (y1 + y2) // 2), (x2 - x1, y2 - y1), 0), 1, -1)
    return float(mask[visible].mean())


def score(method, lookup, negatives, targets):
    rows = []
    for threshold in THRESHOLDS:
        totals, detected, mostly_exposed = Counter(), Counter(), Counter()
        covered = {category: [] for category in ("major-object", "major-edge", "minor")}
        if lookup:
            for key, (category, box, visible) in targets.items():
                boxes = [b for b in lookup[key] if b[4] > threshold]
                x, y, w, h = box
                hit = any(x <= (a + c) / 2 <= x + w and y <= (b + d) / 2 <= y + h
                          for a, b, c, d, _ in boxes)
                share = coverage(boxes, visible)
                totals[category] += 1
                detected[category] += hit
                mostly_exposed[category] += share < 0.5
                covered[category].append(share)
        false = sum(any(b[4] > threshold for b in img) for img in negatives)
        n = len(negatives)
        upper = float(beta.ppf(0.95, false + 1, n - false)) if false < n else 1.0
        rows.append({"method": method, "threshold": threshold, "negative_images": n,
                     "negative_with_box": false, "one_sided_95_upper": upper,
                     "categories": {cat: {"frames": total, "detected": detected[cat],
                                          "mostly_exposed": mostly_exposed[cat],
                                          "mean_covered": mean(covered[cat])}
                                    for cat, total in totals.items()}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()
    targets = load_targets(Path("data"), args.stride)
    results = []
    for path in args.predictions:
        lookup, negatives = {}, []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "negative" in row:
                negatives.append(row["boxes"])
            else:
                lookup[(row["dataset"], row["clip"], row["frame"])] = row["boxes"]
        if not negatives:
            parser.error(f"{path} does not contain any negative-image predictions")
        if path.stem == "egoblur":
            for dataset, clip in {(d, c) for d, c, _ in targets}:
                file = Path("benchmarks/egoblur-gen2") / dataset / "detections" / f"{clip}.json"
                for i, boxes in enumerate(json.loads(file.read_text())["frames"]):
                    lookup[(dataset, clip, i)] = boxes
        results.extend(score(path.stem, lookup, negatives, targets))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
