"""Build minor-v0: minor occlusions, where most of the face stays visible.

Each clip shows one of the faces-v0 peek faces, fully visible except for two brief events
in which a solid shape slides over part of it, holds for a third of a second and leaves:

  arm     a thick rounded bar crossing the face
  hand    an oval over part of the face
  branch  two thin parallel bars sweeping through

Each event covers a chosen share of the face at its hold (8-50%, so 50-92% stays visible).
Same layout as faces-v0, so run_egoblur.py, render_egoblur.py and reconstruct_leaks.py work
with --data data/minor-v0.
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

COVERAGE = {  # share of the face covered at the hold
    "arm": (0.2, 0.3, 0.4, 0.5),
    "hand": (0.15, 0.25, 0.35, 0.45),
    "branch": (0.08, 0.12, 0.18, 0.25),
}
COLORS = {  # BGR, solid fills
    "arm": ((80, 110, 160), (100, 140, 190), (60, 90, 140), (140, 170, 210), (50, 70, 100)),
    "hand": ((80, 110, 160), (100, 140, 190), (60, 90, 140), (140, 170, 210), (50, 70, 100)),
    "branch": ((30, 50, 70), (40, 70, 60), (25, 40, 40), (60, 80, 90)),
}
EVENT_STARTS = (12, 52)
IN, HOLD, OUT = 8, 10, 8


def capsule(cx, cy, theta, length, thick, n=8):
    """Bar with round ends, centred at (cx, cy), running along `theta` radians."""
    d = (math.cos(theta), math.sin(theta))
    r, half = thick / 2, length / 2 - thick / 2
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


def make_event(kind, box, rng):
    """Shape, colour and approach path for one event; returns polygons as a function of path position u."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    size = max(w, h)
    if kind == "hand":
        rx, ry = rng.uniform(0.3, 0.45) * w, rng.uniform(0.35, 0.5) * h
        theta = rng.uniform(0, math.pi)
        approach = rng.uniform(0, math.pi)  # from below or the sides (image y points down)
        reach = max(rx, ry)

        def shape(px, py):
            return [ellipse(px, py, rx, ry, theta)]
    else:
        if kind == "arm":
            theta = math.radians(rng.choice((rng.uniform(-35, 35), rng.uniform(55, 125))))
            thick = rng.uniform(0.3, 0.45) * h
            offsets = (0.0,)
        else:
            theta = math.radians(rng.uniform(20, 160))
            thick = rng.uniform(0.05, 0.09) * h
            spacing = rng.uniform(0.3, 0.5) * h
            offsets = (-spacing / 2, spacing / 2)
        approach = theta + rng.choice((-1, 1)) * math.pi / 2  # bars move across, along their normal
        n = (math.cos(approach), math.sin(approach))
        reach = thick / 2 + max(abs(o) for o in offsets)

        def shape(px, py):
            return [capsule(px + o * n[0], py + o * n[1], theta, 4 * size, thick) for o in offsets]

    start_dist = 0.5 * math.hypot(w, h) + reach + 0.2 * size
    end = (cx + rng.uniform(-0.15, 0.15) * w, cy + rng.uniform(-0.15, 0.15) * h)
    start = (end[0] + start_dist * math.cos(approach), end[1] + start_dist * math.sin(approach))

    def polys_at(u):
        return shape(start[0] + u * (end[0] - start[0]), start[1] + u * (end[1] - start[1]))

    return polys_at, rng.choice(COLORS[kind])


def hold_position(polys_at, box, target, W, H):
    """Earliest point on the path where the shape covers `target` of the face (or its best)."""
    us = np.linspace(0, 1, 101)
    covered = [1 - bd.geo.visible_fraction(box, polys_at(u), W, H) for u in us]
    hit = next((u for u, c in zip(us, covered) if c >= target), None)
    return float(hit if hit is not None else us[int(np.argmax(covered))])


def make_clip(kind, img, rec, ti, rng):
    H, W = img.shape[:2]
    box = rec.faces[ti].box
    x, y, w, h = box
    cam = bd.Camera(rng, W, H)
    view_cx = min(max(x + w / 2 + rng.uniform(-0.2, 0.2) * bd.OUT_W, bd.OUT_W / 2), W - bd.OUT_W / 2)
    view_cy = min(max(y + h / 2 + rng.uniform(-0.1, 0.1) * bd.OUT_H, bd.OUT_H / 2), H - bd.OUT_H / 2)

    events = []
    for start in EVENT_STARTS:
        polys_at, color = make_event(kind, box, rng)
        target = rng.choice(COVERAGE[kind])
        u_hold = hold_position(polys_at, box, target, W, H)
        keys = [(start, 0.0), (start + IN, u_hold), (start + IN + HOLD, u_hold), (start + IN + HOLD + OUT, 0.0)]
        events.append({"keys": keys, "polys_at": polys_at, "color": color, "target": target,
                       "covered": round(1 - bd.geo.visible_fraction(box, polys_at(u_hold), W, H), 3)})

    frames, annotations = [], []
    for t in range(bd.CLIP_FRAMES):
        src = img
        polys = []
        for ev in events:
            first, last = ev["keys"][0][0], ev["keys"][-1][0]
            if first < t < last:
                for poly in ev["polys_at"](bd.keyframes(t, ev["keys"])):
                    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
                    tex = np.full((int(max(ys) - min(ys)) + 2, int(max(xs) - min(xs)) + 2, 3), ev["color"], np.uint8)
                    if src is img:
                        src = img.copy()
                    bd.paint(src, poly, tex, (min(xs), min(ys)))
                    polys.append(poly)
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
    params = [{"target_covered": ev["target"], "covered_at_hold": ev["covered"], "frames": [ev["keys"][0][0], ev["keys"][-1][0]]}
              for ev in events]
    return frames, annotations, params


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--faces", type=Path, default=Path("data/faces-v0"))
    ap.add_argument("--out", type=Path, default=Path("data/minor-v0"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    by_path = {r.path: r for r in read_annotations(args.raw / "wider_face_split.zip")}
    reader = ImageReader(args.raw / "WIDER_val.zip")
    sources = [v["source"] for v in json.loads((args.faces / "manifest.json").read_text())["videos"] if v["kind"] == "peek"]

    (args.out / "video").mkdir(parents=True, exist_ok=True)
    videos = []
    for kind in COVERAGE:
        for i, source in enumerate(sources):
            rec = by_path[source]
            ti = target_face(rec, 80)
            frames, annotations, params = make_clip(kind, reader.read(source), rec, ti, rng)
            name = f"{kind}_{i:02d}"
            bd.write_clip(args.out / "video" / f"{name}.mp4", frames)
            (args.out / "video" / f"{name}.json").write_text(json.dumps({"frames": annotations}))
            print(f"{name}: covered at hold " + ", ".join(f"{p['covered_at_hold']:.0%} (target {p['target_covered']:.0%})" for p in params))
            videos.append({
                "file": f"video/{name}.mp4", "annotations": f"video/{name}.json", "kind": kind,
                "source": source, "fps": bd.FPS, "width": bd.OUT_W, "height": bd.OUT_H,
                "frames": len(frames), "params": {"events": params, "same_face_as": f"peek_{i:02d}"},
            })
    (args.out / "manifest.json").write_text(json.dumps({
        "name": args.out.name,
        "source": "WIDER FACE val, same faces as faces-v0 peek clips",
        "license": "CC BY-NC-ND 4.0 (WIDER FACE): research use only, do not redistribute derived images",
        "videos": videos,
    }, indent=1))


if __name__ == "__main__":
    main()
