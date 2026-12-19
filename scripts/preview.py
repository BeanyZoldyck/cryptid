"""Draw ground truth over dataset samples as contact sheets for eyeballing.

Green box: amodal face (thick = target); label = visible fraction.
Red outline: synthetic occluder.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

TILE_W, TILE_H = 360, 270


def draw(img, faces, occluders):
    img = img.copy()
    for poly in occluders:
        cv2.polylines(img, [np.round(np.asarray(poly)).astype(np.int32)], True, (0, 0, 255), 2)
    for f in faces:
        if f["invalid"]:
            continue
        x, y, w, h = f["box"]
        p0, p1 = (int(x), int(y)), (int(x + w), int(y + h))
        cv2.rectangle(img, p0, p1, (0, 255, 0), 3 if f["target"] else 1)
        if f["target"] or f["wider_occlusion"]:
            label = f"{f['visible_fraction']:.2f}" + (f" occ{f['wider_occlusion']}" if f["wider_occlusion"] else "")
            org = (max(int(x), 2), max(int(y) - 6, 14))
            cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return img


def fit(img, caption):
    h, w = img.shape[:2]
    s = min(TILE_W / w, TILE_H / h)
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    tile = np.full((TILE_H + 22, TILE_W, 3), 32, np.uint8)
    tile[: small.shape[0], : small.shape[1]] = small
    cv2.putText(tile, caption, (4, TILE_H + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return tile


def sheet(tiles, cols):
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/faces-v0"))
    ap.add_argument("--per-kind", type=int, default=12)
    args = ap.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    out_dir = args.data / "previews"
    out_dir.mkdir(exist_ok=True)
    rng = random.Random(0)

    by_kind = defaultdict(list)
    for im in manifest.get("images", []):
        by_kind[im["kind"]].append(im)
    for kind, items in by_kind.items():
        tiles = []
        for im in rng.sample(items, min(args.per_kind, len(items))):
            img = cv2.imread(str(args.data / im["file"]))
            caption = Path(im["file"]).stem + (f"  target v={im['visible_target']}" if im["visible_target"] else "")
            tiles.append(fit(draw(img, im["faces"], im["occluders"]), caption))
        cv2.imwrite(str(out_dir / f"images_{kind}.jpg"), sheet(tiles, 4))

    by_kind = defaultdict(list)
    for v in manifest["videos"]:
        by_kind[v["kind"]].append(v)
    for kind, clips in by_kind.items():
        rows = []
        for v in clips[:4]:
            ann = json.loads((args.data / v["annotations"]).read_text())["frames"]
            cap = cv2.VideoCapture(str(args.data / v["file"]))
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            for t in np.linspace(0, len(frames) - 1, 6).astype(int):
                target = [f for f in ann[t]["faces"] if f["target"]]
                vis = f"{target[0]['visible_fraction']:.2f}" if target else "off-frame"
                rows.append(fit(draw(frames[t], ann[t]["faces"], ann[t]["occluders"]), f"{Path(v['file']).stem} t={t} v={vis}"))
        cv2.imwrite(str(out_dir / f"video_{kind}.jpg"), sheet(rows, 6))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
