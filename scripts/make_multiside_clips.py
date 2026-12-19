"""Build peek4-v0: the faces-v0 peek clips, with the face peeking out from all four sides.

Same wall occluder, faces, peak sizes and timing as the faces-v0 peek clips, but each clip
has four peeks: the wall hides the face from the left, right, top and bottom in turn (in a
random order, each edge tilted by up to 15 degrees), so the slivers that leak wrap around
the face. The wall switches sides only while the face is fully hidden.

Same layout as faces-v0, so run_egoblur.py, render_egoblur.py and reconstruct_leaks.py work
with --data data/peek4-v0.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import build_dataset as bd  # noqa: E402

from cryptid.wider import ImageReader, read_annotations, target_face  # noqa: E402

SIDES = ("left", "right", "top", "bottom")
SMALL_PEAKS, LARGE_PEAKS = (0.1, 0.2, 0.3), (0.35, 0.5, 0.7)  # as in the faces-v0 peek clips
PEEK_FRAMES = 45  # 10 hidden, 15 rising, 10 held, 10 falling: the faces-v0 peek timing
HIDDEN = -0.2  # wall edge position that covers the whole face


def make_clip(img, rec, ti, rng, textures):
    H, W = img.shape[:2]
    box = rec.faces[ti].box
    x, y, w, h = box
    cam = bd.Camera(rng, W, H)
    view_cx = min(max(x + w / 2 + rng.uniform(-0.2, 0.2) * bd.OUT_W, bd.OUT_W / 2), W - bd.OUT_W / 2)
    view_cy = min(max(y + h / 2 + rng.uniform(-0.1, 0.1) * bd.OUT_H, bd.OUT_H / 2), H - bd.OUT_H / 2)

    sides = list(SIDES)
    rng.shuffle(sides)
    peeks = []
    for i, side in enumerate(sides):
        extent = 4.0 * (w if side in ("left", "right") else h)
        tilt = rng.uniform(-15, 15)
        hidden = bd.wall_polygon(side, bd.wall_edge(side, box, HIDDEN), extent, box, tilt, H, W)
        xs, ys = [p[0] for p in hidden], [p[1] for p in hidden]
        peeks.append({
            "side": side,
            "peak": rng.choice(SMALL_PEAKS if i % 2 == 0 else LARGE_PEAKS),
            "tilt_deg": round(tilt, 2),
            "extent": extent,
            # The wall only slides, so its bounding box keeps this size and the texture rides along.
            "texture": textures.sample(max(xs) - min(xs), max(ys) - min(ys)),
        })

    frames, annotations = [], []
    for t in range(PEEK_FRAMES * len(peeks)):
        p = peeks[t // PEEK_FRAMES]
        local = t % PEEK_FRAMES
        keys = [(0, HIDDEN), (10, HIDDEN), (25, p["peak"]), (35, p["peak"]), (44, HIDDEN)]
        edge = bd.wall_edge(p["side"], box, bd.keyframes(local, keys))
        poly = bd.wall_polygon(p["side"], edge, p["extent"], box, p["tilt_deg"], H, W)
        src = img.copy()
        bd.paint(src, poly, p["texture"], (min(q[0] for q in poly), min(q[1] for q in poly)))
        scale, tx, ty = cam.matrix(t, view_cx, view_cy)
        M = np.float32([[scale, 0, tx], [0, scale, ty]])
        frames.append(bd.cv2.warpAffine(src, M, (bd.OUT_W, bd.OUT_H), flags=bd.cv2.INTER_LINEAR,
                                        borderMode=bd.cv2.BORDER_REPLICATE))
        boxes = [bd.geo.transform_box(f.box, scale, tx, ty) for f in rec.faces]
        occluders = [bd.geo.transform_polygon(poly, scale, tx, ty)]
        annotations.append({
            "faces": bd.face_entries(rec, boxes, occluders, bd.OUT_W, bd.OUT_H, ti),
            "occluders": [[[round(a, 1), round(b, 1)] for a, b in q] for q in occluders],
        })
    params = [{k: v for k, v in p.items() if k in ("side", "peak", "tilt_deg")} for p in peeks]
    return frames, annotations, params


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--faces", type=Path, default=Path("data/faces-v0"))
    ap.add_argument("--out", type=Path, default=Path("data/peek4-v0"))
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
        frames, annotations, params = make_clip(reader.read(source), rec, ti, rng, textures)
        name = f"peek4_{i:02d}"
        bd.write_clip(args.out / "video" / f"{name}.mp4", frames)
        (args.out / "video" / f"{name}.json").write_text(json.dumps({"frames": annotations}))
        print(f"{name}: " + ", ".join(f"{p['side']} {p['peak']:.0%}" for p in params))
        videos.append({
            "file": f"video/{name}.mp4", "annotations": f"video/{name}.json", "kind": "peek4",
            "source": source, "fps": bd.FPS, "width": bd.OUT_W, "height": bd.OUT_H,
            "frames": len(frames), "params": {"peeks": params, "same_face_as": f"peek_{i:02d}"},
        })
    (args.out / "manifest.json").write_text(json.dumps({
        "name": args.out.name,
        "source": "WIDER FACE val, same faces as faces-v0 peek clips",
        "license": "CC BY-NC-ND 4.0 (WIDER FACE): research use only, do not redistribute derived images",
        "videos": videos,
    }, indent=1))


if __name__ == "__main__":
    main()
