"""Build the faces-v0 evaluation set from WIDER FACE val.

Splits
  clean          unoccluded faces: the regular baseline
  real_occluded  faces WIDER annotators marked as partially or heavily occluded
                 (their box is the annotator's estimate of the full face)
  synthetic      the clean images again with a known occluder: frame-edge truncation,
                 a straight-edged pillar/doorframe, or an irregular blob, each leaving a
                 chosen fraction of the target face visible
  video          short clips made from clean stills: a doorframe the face peeks out of,
                 a bar passing in front, and a camera pan that pushes the face off-frame

Every face box is amodal. `visible_fraction` is the share of the box that is inside
the frame and not covered by a known occluder; WIDER's own occlusion (real_occluded)
is not included in it and is flagged by `wider_occlusion` instead.
"""

import argparse
import json
import math
import random
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from cryptid import geometry as geo
from cryptid.wider import Face, ImageReader, Record, read_annotations

VISIBLE_TARGETS = (0.1, 0.2, 0.35, 0.5, 0.7)
OUT_W, OUT_H, FPS, CLIP_FRAMES = 640, 360, 30, 90


def is_clean(face: Face, min_side: int) -> bool:
    return (
        not face.invalid
        and face.occlusion == 0
        and face.blur < 2
        and face.pose == 0
        and min(face.box[2:]) >= min_side
    )


def pick(records, predicate, n, rng, used, per_event=3):
    pool = [r for r in records if r.path not in used and any(predicate(f) for f in r.faces)]
    rng.shuffle(pool)
    counts = defaultdict(int)
    out = []
    for r in pool:
        if counts[r.event] >= per_event:
            continue
        counts[r.event] += 1
        out.append(r)
        used.add(r.path)
        if len(out) == n:
            break
    return out


def target_face(rec: Record, min_side: int) -> int:
    clean = [i for i, f in enumerate(rec.faces) if is_clean(f, min_side)]
    return max(clean, key=lambda i: rec.faces[i].box[2] * rec.faces[i].box[3])


def face_entries(rec, boxes, occluders, width, height, target=None):
    out = []
    for i, (face, box) in enumerate(zip(rec.faces, boxes)):
        if box[0] >= width or box[1] >= height or box[0] + box[2] <= 0 or box[1] + box[3] <= 0:
            continue
        out.append({
            "box": [round(v, 2) for v in box],
            "visible_fraction": round(geo.visible_fraction(box, occluders, width, height), 4),
            "wider_occlusion": face.occlusion,
            "invalid": face.invalid,
            "target": i == target,
        })
    return out


class Textures:
    """Occluder fill: face-free crops of other WIDER images, or flat painted surfaces."""

    def __init__(self, records, reader, rng):
        self.records = records
        self.reader = reader
        self.rng = rng

    def sample(self, w: int, h: int) -> np.ndarray:
        w, h = max(int(w), 2), max(int(h), 2)
        if self.rng.random() < 0.25:
            return self._flat(w, h)
        for _ in range(50):
            rec = self.rng.choice(self.records)
            img = self.reader.read(rec.path)
            H, W = img.shape[:2]
            s = min(1.0, W / w, H / h)
            cw, ch = int(w * s), int(h * s)
            x = self.rng.randint(0, W - cw)
            y = self.rng.randint(0, H - ch)
            if not any(self._overlaps((x, y, cw, ch), f.box) for f in rec.faces):
                return cv2.resize(img[y : y + ch, x : x + cw], (w, h), interpolation=cv2.INTER_LINEAR)
        return self._flat(w, h)

    @staticmethod
    def _overlaps(crop, face_box, pad=0.5):
        fx, fy, fw, fh = face_box
        fx, fy, fw, fh = fx - pad * fw, fy - pad * fh, fw * (1 + 2 * pad), fh * (1 + 2 * pad)
        x, y, w, h = crop
        return x < fx + fw and fx < x + w and y < fy + fh and fy < y + h

    def _flat(self, w, h):
        color = np.array([self.rng.randint(30, 230) for _ in range(3)], np.float32)
        ramp = np.linspace(-25, 25, h, dtype=np.float32)[:, None, None]
        noise = np.random.default_rng(self.rng.randint(0, 2**31)).normal(0, 5, (h, w, 3))
        return np.clip(color + ramp + noise, 0, 255).astype(np.uint8)


def paint(img, poly, tex: np.ndarray, origin):
    """Paste `tex` (whose top-left sits at `origin`) into `img` wherever `poly` covers."""
    H, W = img.shape[:2]
    mask = geo.rasterize([poly], W, H)
    canvas = np.zeros_like(img)
    ox, oy = int(round(origin[0])), int(round(origin[1]))
    th, tw = tex.shape[:2]
    x0, y0, x1, y1 = max(ox, 0), max(oy, 0), min(ox + tw, W), min(oy + th, H)
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = tex[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
    img[mask] = canvas[mask]


def wall_polygon(side, edge, extent, face_box, tilt_deg, H, W):
    """A pillar/doorframe band `extent` px wide whose inner edge sits at `edge`, tilted slightly."""
    x, y, w, h = face_box
    cx, cy = x + w / 2, y + h / 2
    t = math.tan(math.radians(tilt_deg))
    if side in ("left", "right"):
        d0, d1 = t * (-10 - cy), t * (H + 10 - cy)
        outer = edge - extent if side == "left" else edge + extent
        return [(outer + d0, -10), (edge + d0, -10), (edge + d1, H + 10), (outer + d1, H + 10)]
    d0, d1 = t * (-10 - cx), t * (W + 10 - cx)
    outer = edge - extent if side == "top" else edge + extent
    return [(-10, outer + d0), (-10, edge + d0), (W + 10, edge + d1), (W + 10, outer + d1)]


def wall_edge(side, face_box, visible):
    """Inner-edge position that leaves `visible` of the face uncovered (negative visible hides it all)."""
    x, y, w, h = face_box
    return {
        "left": x + (1 - visible) * w,
        "right": x + visible * w,
        "top": y + (1 - visible) * h,
        "bottom": y + visible * h,
    }[side]


def blob_polygon(face_box, visible, rng, W, H):
    x, y, w, h = face_box
    cx = x + w / 2 + rng.uniform(-0.35, 0.35) * w
    cy = y + h / 2 + rng.uniform(-0.35, 0.35) * h
    # Evenly spaced, jittered angles keep the polygon star-shaped around its centre, so
    # coverage grows monotonically with scale and the bisection below converges.
    angles = [2 * math.pi * k / 14 + rng.uniform(-0.15, 0.15) for k in range(14)]
    aspect = rng.uniform(0.6, 1.6)
    radii = [1 + rng.uniform(-0.3, 0.3) for _ in angles]
    unit = [(r * math.cos(a) * aspect, r * math.sin(a)) for r, a in zip(radii, angles)]

    def poly(s):
        return [(cx + s * ux, cy + s * uy) for ux, uy in unit]

    lo, hi = 0.0, 3.0 * max(w, h)
    for _ in range(20):
        mid = (lo + hi) / 2
        if geo.visible_fraction(face_box, [poly(mid)], W, H) > visible:
            lo = mid
        else:
            hi = mid
    return poly(hi)


def synth_truncated(img, rec, ti, visible, rng):
    H, W = img.shape[:2]
    x, y, w, h = rec.faces[ti].box
    sides = ["left", "right", "top", "bottom"]
    rng.shuffle(sides)
    span = max(4 * max(w, h), 400)
    for side in sides:
        # The frame edge cuts the face so that `visible` of it stays inside; the crop must
        # still reach at least half a face past the face's far side.
        if side == "left":
            x0 = x + (1 - visible) * w
            x1 = min(W, x0 + span)
            ok = x1 >= x + 1.5 * w
        elif side == "right":
            x1 = x + visible * w
            x0 = max(0, x1 - span)
            ok = x0 <= x - 0.5 * w
        elif side == "top":
            y0 = y + (1 - visible) * h
            y1 = min(H, y0 + span)
            ok = y1 >= y + 1.5 * h
        else:
            y1 = y + visible * h
            y0 = max(0, y1 - span)
            ok = y0 <= y - 0.5 * h
        if not ok:
            continue
        # The other axis must hold the whole face, or the crop truncates it twice.
        if side in ("left", "right"):
            ch = min(H, max(round((x1 - x0) * 0.75), round(1.3 * h)))
            y0 = min(max(0, y + h / 2 - ch / 2), H - ch)
            y1 = y0 + ch
            ok = y0 <= y and y + h <= y1
        else:
            cw = min(W, max(round((y1 - y0) * 4 / 3), round(1.3 * w)))
            x0 = min(max(0, x + w / 2 - cw / 2), W - cw)
            x1 = x0 + cw
            ok = x0 <= x and x + w <= x1
        x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
        if not ok or min(x1 - x0, y1 - y0) < 200:
            continue
        out = img[y0:y1, x0:x1].copy()
        boxes = [geo.transform_box(f.box, 1.0, -x0, -y0) for f in rec.faces]
        return out, boxes, [], {"side": side, "crop": [x0, y0, x1, y1]}
    return None


def synth_wall(img, rec, ti, visible, rng, textures):
    H, W = img.shape[:2]
    box = rec.faces[ti].box
    side = rng.choices(["left", "right", "top", "bottom"], weights=[4, 4, 1, 2])[0]
    extent = rng.uniform(1.5, 4.0) * (box[2] if side in ("left", "right") else box[3])
    tilt = rng.uniform(-6, 6)
    poly = wall_polygon(side, wall_edge(side, box, visible), extent, box, tilt, H, W)
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    tex = textures.sample(max(xs) - min(xs), max(ys) - min(ys))
    out = img.copy()
    paint(out, poly, tex, (min(xs), min(ys)))
    boxes = [tuple(map(float, f.box)) for f in rec.faces]
    return out, boxes, [poly], {"side": side, "tilt_deg": round(tilt, 2)}


def synth_blob(img, rec, ti, visible, rng, textures):
    H, W = img.shape[:2]
    poly = blob_polygon(rec.faces[ti].box, visible, rng, W, H)
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    tex = textures.sample(max(xs) - min(xs), max(ys) - min(ys))
    out = img.copy()
    paint(out, poly, tex, (min(xs), min(ys)))
    boxes = [tuple(map(float, f.box)) for f in rec.faces]
    return out, boxes, [poly], {}


def smoothstep(a, b, t):
    t = min(max(t, 0.0), 1.0)
    return a + (b - a) * t * t * (3 - 2 * t)


def keyframes(t, keys):
    """Piecewise smoothstep through (frame, value) keys."""
    for (f0, v0), (f1, v1) in zip(keys, keys[1:]):
        if t <= f1:
            return smoothstep(v0, v1, (t - f0) / max(f1 - f0, 1))
    return keys[-1][1]


class Camera:
    """Hand-held-looking crop: slow drift plus a slight breathing zoom over the still."""

    def __init__(self, rng, W, H):
        self.W, self.H = W, H
        self.phase = [rng.uniform(0, 2 * math.pi) for _ in range(5)]

    def matrix(self, t, cx, cy):
        p = self.phase
        zoom = 1.0 + 0.02 * (1 + math.sin(t / 23 + p[0]))
        jx = 5 * math.sin(t / 11 + p[1]) + 2 * math.sin(t / 3.7 + p[2])
        jy = 4 * math.sin(t / 13 + p[3]) + 2 * math.sin(t / 4.1 + p[4])
        ww, wh = OUT_W / zoom, OUT_H / zoom
        wx = min(max(cx + jx - ww / 2, 0), self.W - ww)
        wy = min(max(cy + jy - wh / 2, 0), self.H - wh)
        return zoom, -zoom * wx, -zoom * wy


def write_clip(path: Path, frames):
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{OUT_W}x{OUT_H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for {path}")


def make_clip(kind, img, rec, ti, rng, textures):
    H, W = img.shape[:2]
    x, y, w, h = rec.faces[ti].box
    fcx, fcy = x + w / 2, y + h / 2
    cam = Camera(rng, W, H)
    # Frame the face off-centre, as a person rarely sits dead centre.
    view_cx = min(max(fcx + rng.uniform(-0.2, 0.2) * OUT_W, OUT_W / 2), W - OUT_W / 2)
    view_cy = min(max(fcy + rng.uniform(-0.1, 0.1) * OUT_H, OUT_H / 2), H - OUT_H / 2)
    params = {}
    occluder_at = lambda t: None  # noqa: E731
    view_at = lambda t: (view_cx, view_cy)  # noqa: E731

    if kind == "peek":
        side = rng.choice(["left", "right"])
        p1, p2 = rng.choice((0.1, 0.2, 0.3)), rng.choice((0.35, 0.5, 0.7))
        keys = [(0, -0.2), (10, -0.2), (25, p1), (35, p1), (45, -0.2), (55, -0.2), (70, p2), (80, p2), (89, -0.2)]
        extent = 4.0 * w
        tex = textures.sample(extent + 2 * w, H + 20)
        params = {"side": side, "peaks": [p1, p2]}

        def occluder_at(t):
            edge = wall_edge(side, (x, y, w, h), keyframes(t, keys))
            poly = wall_polygon(side, edge, extent, (x, y, w, h), 0.0, H, W)
            return poly, (min(p[0] for p in poly), -10)

    elif kind == "pass":
        bw = rng.uniform(0.4, 1.3) * w
        direction = rng.choice([1, -1])
        start, end = x - bw - 0.5 * w, x + w + 0.5 * w
        if direction < 0:
            start, end = end, start
        tex = textures.sample(bw, H + 20)
        params = {"bar_width_rel": round(bw / w, 3), "direction": direction}

        def occluder_at(t):
            bx = start + (end - start) * min(max((t - 10) / 70, 0), 1)
            poly = [(bx, -10), (bx + bw, -10), (bx + bw, H + 10), (bx, H + 10)]
            return poly, (bx, -10)

    elif kind == "pan":
        v = rng.choice((0.1, 0.25, 0.4))
        # Face centre in output coords when only `v` of it remains inside the chosen edge.
        exits = {"left": (1 - v) * w - w / 2 + OUT_W / 2, "right": -(1 - v) * w + w / 2 - OUT_W / 2}
        sides = [s for s in exits if 0 <= fcx + exits[s] - OUT_W / 2 and fcx + exits[s] + OUT_W / 2 <= W]
        if not sides:
            return None
        side = rng.choice(sides)
        keys = [(0, view_cx), (15, view_cx), (45, fcx + exits[side]), (60, fcx + exits[side]), (89, view_cx)]
        params = {"side": side, "min_visible": v}

        def view_at(t):
            return keyframes(t, keys), view_cy

    frames, annotations = [], []
    for t in range(CLIP_FRAMES):
        src = img
        occluders_src = []
        occ = occluder_at(t)
        if occ is not None:
            poly, origin = occ
            src = img.copy()
            paint(src, poly, tex, origin)
            occluders_src = [poly]
        # Pan clips move the camera by exactly the scripted amount, so no jitter there.
        if kind == "pan":
            cx, cy = view_at(t)
            scale, tx, ty = 1.0, OUT_W / 2 - cx, OUT_H / 2 - cy
        else:
            scale, tx, ty = cam.matrix(t, *view_at(t))
        M = np.float32([[scale, 0, tx], [0, scale, ty]])
        frames.append(cv2.warpAffine(src, M, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        boxes = [geo.transform_box(f.box, scale, tx, ty) for f in rec.faces]
        occluders = [geo.transform_polygon(p, scale, tx, ty) for p in occluders_src]
        annotations.append({
            "faces": face_entries(rec, boxes, occluders, OUT_W, OUT_H, ti),
            "occluders": [[[round(a, 1), round(b, 1)] for a, b in p] for p in occluders],
        })
    return frames, annotations, params


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/faces-v0"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", type=int, default=120)
    ap.add_argument("--occluded", type=int, default=60, help="per WIDER occlusion level")
    ap.add_argument("--clips", type=int, default=8, help="per video kind")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    records = read_annotations(args.raw / "wider_face_split.zip")
    reader = ImageReader(args.raw / "WIDER_val.zip")
    textures = Textures([r for r in records if r.faces], reader, random.Random(args.seed + 1))
    used = set()

    clean = pick(records, lambda f: is_clean(f, 80), args.clean, rng, used)
    partial = pick(records, lambda f: not f.invalid and f.occlusion == 1 and min(f.box[2:]) >= 48, args.occluded, rng, used)
    heavy = pick(records, lambda f: not f.invalid and f.occlusion == 2 and min(f.box[2:]) >= 48, args.occluded, rng, used)

    images = []

    def save(img, split, name, rec, boxes, occluders, kind, target=None, params=None, visible_target=None):
        rel = Path("images") / split / f"{name}.jpg"
        (args.out / rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        H, W = img.shape[:2]
        images.append({
            "file": str(rel),
            "split": split,
            "kind": kind,
            "source": rec.path,
            "width": W,
            "height": H,
            "visible_target": visible_target,
            "params": params or {},
            "occluders": [[[round(a, 1), round(b, 1)] for a, b in p] for p in occluders],
            "faces": face_entries(rec, boxes, occluders, W, H, target),
        })

    for split, recs, kind in (("real_occluded", partial, "wider_partial"), ("real_occluded", heavy, "wider_heavy")):
        for i, rec in enumerate(recs):
            img = reader.read(rec.path)
            save(img, split, f"{kind}_{i:03d}", rec, [f.box for f in rec.faces], [], kind)

    for i, rec in enumerate(clean):
        img = reader.read(rec.path)
        ti = target_face(rec, 80)
        save(img, "clean", f"clean_{i:03d}", rec, [f.box for f in rec.faces], [], "none", ti)
        for kind, fn in (
            ("truncated", lambda v: synth_truncated(img, rec, ti, v, rng)),
            ("wall", lambda v: synth_wall(img, rec, ti, v, rng, textures)),
            ("blob", lambda v: synth_blob(img, rec, ti, v, rng, textures)),
        ):
            v = rng.choice(VISIBLE_TARGETS)
            result = fn(v)
            if result is None:
                continue
            out, boxes, occluders, params = result
            if abs(geo.visible_fraction(boxes[ti], occluders, out.shape[1], out.shape[0]) - v) > 0.05:
                continue
            params["base"] = f"clean_{i:03d}"
            save(out, "synthetic", f"{kind}_{i:03d}", rec, boxes, occluders, kind, ti, params, v)
        print(f"images: {i + 1}/{len(clean)} clean bases", end="\r", flush=True)
    print()

    videos = []
    video_bases = [
        r for r in clean
        if 60 <= r.faces[target_face(r, 80)].box[2] <= 200 and reader.read(r.path).shape[1] >= 720
    ]
    rng.shuffle(video_bases)
    (args.out / "video").mkdir(parents=True, exist_ok=True)
    for kind in ("peek", "pass", "pan"):
        made = 0
        for rec in video_bases:
            if made == args.clips:
                break
            img = reader.read(rec.path)
            if img.shape[0] < OUT_H + 40:
                continue
            ti = target_face(rec, 80)
            result = make_clip(kind, img, rec, ti, rng, textures)
            if result is None:
                continue
            frames, annotations, params = result
            name = f"{kind}_{made:02d}"
            write_clip(args.out / "video" / f"{name}.mp4", frames)
            (args.out / "video" / f"{name}.json").write_text(json.dumps({"frames": annotations}))
            videos.append({
                "file": f"video/{name}.mp4",
                "annotations": f"video/{name}.json",
                "kind": kind,
                "source": rec.path,
                "fps": FPS,
                "width": OUT_W,
                "height": OUT_H,
                "frames": CLIP_FRAMES,
                "params": params,
            })
            made += 1
            print(f"video: {kind} {made}/{args.clips}", end="\r", flush=True)
        print()

    manifest = {
        "name": args.out.name,
        "seed": args.seed,
        "source": "WIDER FACE validation set (http://shuoyang1213.me/WIDERFACE/)",
        "license": "CC BY-NC-ND 4.0 (WIDER FACE): research use only, do not redistribute derived images",
        "box_format": "x, y, w, h in pixels; amodal (full face extent, may extend outside the frame)",
        "images": images,
        "videos": videos,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    counts = defaultdict(int)
    for im in images:
        counts[(im["split"], im["kind"])] += 1
    for k, n in sorted(counts.items()):
        print(f"{k[0]:14s} {k[1]:14s} {n}")
    print(f"videos: {len(videos)}")


if __name__ == "__main__":
    main()
