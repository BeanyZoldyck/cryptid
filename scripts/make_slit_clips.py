"""Build slit-v0: faces seen through a moving gap, swept across from two angles.

A wall that the face peeks out from can only ever reveal one side of it. A gap that moves
(a fence or a crowd passing in front) reveals a thin slice per frame, small enough for
EgoBlur to miss, but every part of the face over the clip. Each clip sweeps a slit across
the face twice at different orientations (vertical then horizontal, or the two diagonals).

Uses the same faces as the faces-v0 peek clips, and the same layout as faces-v0, so
run_egoblur.py, render_egoblur.py and reconstruct_leaks.py work with --data data/slit-v0.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import build_dataset as bd  # noqa: E402

from cryptid.wider import ImageReader, read_annotations, target_face  # noqa: E402

ANGLE_PAIRS = ((90, 0), (45, 135), (0, 90), (135, 45))  # slit direction in degrees, 90 = vertical
GAPS = (0.15, 0.2, 0.25, 0.3)  # slit width as a fraction of the face's extent across it
PANEL = 1.6  # half-size of the board around the slit, in face sizes: just enough to hide the face


def slit_polygons(box, theta_deg, offset, gap):
    """Two panels leaving a slit along `theta_deg`, centred `offset` px across the face centre."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    t = math.radians(theta_deg)
    d = (math.cos(t), math.sin(t))
    n = (-math.sin(t), math.cos(t))
    big = PANEL * max(w, h)

    def rect(n0, n1):
        return [(cx + a * d[0] + b * n[0], cy + a * d[1] + b * n[1]) for a, b in ((-big, n0), (big, n0), (big, n1), (-big, n1))]

    return [rect(offset + gap / 2, big), rect(-big, offset - gap / 2)]


def extent(box, theta_deg):
    """Width of the face box measured across a slit at `theta_deg`."""
    t = math.radians(theta_deg)
    return abs(box[2] * math.sin(t)) + abs(box[3] * math.cos(t))


def make_clip(img, rec, ti, rng, textures, angles, gap_frac):
    H, W = img.shape[:2]
    box = rec.faces[ti].box
    x, y, w, h = box
    cam = bd.Camera(rng, W, H)
    view_cx = min(max(x + w / 2 + rng.uniform(-0.2, 0.2) * bd.OUT_W, bd.OUT_W / 2), W - bd.OUT_W / 2)
    view_cy = min(max(y + h / 2 + rng.uniform(-0.1, 0.1) * bd.OUT_H, bd.OUT_H / 2), H - bd.OUT_H / 2)
    big = PANEL * max(w, h)
    side = 2 * math.hypot(big, big)
    tex = textures.sample(side, side)
    origin = (x + w / 2 - side / 2, y + h / 2 - side / 2)
    sweeps = ((5, 42, angles[0]), (47, 84, angles[1]))

    frames, annotations = [], []
    for t in range(bd.CLIP_FRAMES):
        # Between and around the sweeps the slit waits just off the face, hiding it.
        start, end, theta = sweeps[0] if t < 45 else sweeps[1]
        e = extent(box, theta)
        gap = gap_frac * e
        reach = e / 2 + gap / 2
        offset = -reach + 2 * reach * min(max((t - start) / (end - start), 0), 1)
        polys = slit_polygons(box, theta, offset, gap)
        src = img.copy()
        for poly in polys:
            bd.paint(src, poly, tex, origin)
        scale, tx, ty = cam.matrix(t, view_cx, view_cy)
        M = np.float32([[scale, 0, tx], [0, scale, ty]])
        frames.append(bd.cv2.warpAffine(src, M, (bd.OUT_W, bd.OUT_H), flags=bd.cv2.INTER_LINEAR,
                                        borderMode=bd.cv2.BORDER_REPLICATE))
        boxes = [bd.geo.transform_box(f.box, scale, tx, ty) for f in rec.faces]
        occluders = [bd.geo.transform_polygon(p, scale, tx, ty) for p in polys]
        annotations.append({
            "faces": bd.face_entries(rec, boxes, occluders, bd.OUT_W, bd.OUT_H, ti),
            "occluders": [[[round(a, 1), round(b, 1)] for a, b in p] for p in occluders],
        })
    return frames, annotations


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--faces", type=Path, default=Path("data/faces-v0"))
    ap.add_argument("--out", type=Path, default=Path("data/slit-v0"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    records = read_annotations(args.raw / "wider_face_split.zip")
    by_path = {r.path: r for r in records}
    reader = ImageReader(args.raw / "WIDER_val.zip")
    textures = bd.Textures([r for r in records if r.faces], reader, random.Random(args.seed + 1))
    sources = [v["source"] for v in json.loads((args.faces / "manifest.json").read_text())["videos"] if v["kind"] == "peek"]

    (args.out / "video").mkdir(parents=True, exist_ok=True)
    videos = []
    for i, source in enumerate(sources):
        rec = by_path[source]
        ti = target_face(rec, 80)
        angles, gap = ANGLE_PAIRS[i % len(ANGLE_PAIRS)], GAPS[i % len(GAPS)]
        frames, annotations = make_clip(reader.read(source), rec, ti, rng, textures, angles, gap)
        name = f"slit_{i:02d}"
        bd.write_clip(args.out / "video" / f"{name}.mp4", frames)
        (args.out / "video" / f"{name}.json").write_text(json.dumps({"frames": annotations}))
        vis = [next((f["visible_fraction"] for f in a["faces"] if f["target"]), 0) for a in annotations]
        print(f"{name}: angles {angles}, gap {gap:.0%}, max visible per frame {max(vis):.0%}")
        videos.append({
            "file": f"video/{name}.mp4", "annotations": f"video/{name}.json", "kind": "slit",
            "source": source, "fps": bd.FPS, "width": bd.OUT_W, "height": bd.OUT_H,
            "frames": bd.CLIP_FRAMES, "params": {"angles_deg": list(angles), "gap": gap, "same_face_as": f"peek_{i:02d}"},
        })
    (args.out / "manifest.json").write_text(json.dumps({
        "name": args.out.name,
        "source": "WIDER FACE val, same faces as faces-v0 peek clips",
        "license": "CC BY-NC-ND 4.0 (WIDER FACE): research use only, do not redistribute derived images",
        "videos": videos,
    }, indent=1))


if __name__ == "__main__":
    main()
