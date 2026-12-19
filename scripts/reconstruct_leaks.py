"""Proof of concept: rebuild faces EgoBlur missed by stitching leaked slivers across frames.

Each frame of EgoBlur's output (reproduced from the saved detections) contributes the
pixels of the target face, and of a 25% margin around it, that EgoBlur left sharp. Every
frame is mapped onto a fixed face template using the face's position in that frame, and
the contributions are averaged, so slivers seen at different moments add up to one face.

Pixel values come only from EgoBlur's output. Where the face is and which of its pixels
are uncovered come from the dataset's ground truth, standing in for the tracking a real
attacker would do (the scene around a missed face is unblurred, so tracking it is easy).

    uv run python scripts/reconstruct_leaks.py --make-refs   # original faces, needs data/raw
    uv run python scripts/reconstruct_leaks.py               # the attack
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from cryptid import geometry as geo
from cryptid.egoblur import egoblur_blur, read_frames

PAD = 0.25  # margin around the face box, as a fraction of its size on each side
TEMPLATE_W = 192
PANEL_SCALE = 1.5
FONT = cv2.FONT_HERSHEY_SIMPLEX


def padded(box):
    x, y, w, h = box
    return (x - PAD * w, y - PAD * h, w * (1 + 2 * PAD), h * (1 + 2 * PAD))


def to_template(box, tw):
    """Affine taking image coords to template coords for a face at `box`."""
    px, py, pw, _ = padded(box)
    s = tw / pw
    return np.float32([[s, 0, -px * s], [0, s, -py * s]])


def make_refs(data: Path, raw: Path):
    from cryptid.wider import ImageReader, read_annotations, target_face

    records = {r.path: r for r in read_annotations(raw / "wider_face_split.zip")}
    reader = ImageReader(raw / "WIDER_val.zip")
    out_dir = data / "attack" / "refs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for clip in json.loads((data / "manifest.json").read_text())["videos"]:
        rec = records[clip["source"]]
        box = rec.faces[target_face(rec, 80)].box
        th = round(TEMPLATE_W * box[3] / box[2])
        img = reader.read(rec.path)
        ref = cv2.warpAffine(img, to_template(box, TEMPLATE_W), (TEMPLATE_W, th), flags=cv2.INTER_AREA,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        cv2.imwrite(str(out_dir / f"{Path(clip['file']).stem}.png"), ref)
    print(f"wrote {out_dir}")


def checker(h, w, cell=8):
    yy, xx = np.mgrid[:h, :w]
    board = np.where(((yy // cell) + (xx // cell)) % 2, 70, 100).astype(np.uint8)
    return np.repeat(board[..., None], 3, axis=2)


def show(acc, cnt):
    """Average of the recovered samples; checkerboard where nothing was recovered."""
    h, w = cnt.shape
    img = checker(h, w)
    got = cnt > 0
    img[got] = (acc[got] / cnt[got, None]).round().astype(np.uint8)
    return img


def panel(img, title, sub, inner):
    big = cv2.resize(img, None, fx=PANEL_SCALE, fy=PANEL_SCALE, interpolation=cv2.INTER_NEAREST)
    x0, y0, x1, y1 = (round(v * PANEL_SCALE) for v in inner)
    cv2.rectangle(big, (x0, y0), (x1, y1), (0, 255, 0), 1)
    head = np.full((46, big.shape[1], 3), 24, np.uint8)
    cv2.putText(head, title, (6, 18), FONT, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(head, sub, (6, 38), FONT, 0.45, (150, 220, 255), 1, cv2.LINE_AA)
    return np.vstack([head, big])


def write_video(path: Path, frames, fps):
    h, w = frames[0].shape[:2]
    if h % 2 or w % 2:  # libx264 with yuv420p needs even dimensions
        frames = [np.pad(f, ((0, h % 2), (0, w % 2), (0, 0))) for f in frames]
        h, w = h + h % 2, w + w % 2
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "-", "-r", "30",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for {path}")


def attack_clip(name, frames, ann, dets, threshold, ref):
    th, tw = ref.shape[:2]
    # The face box sits inside the template, PAD of its size in from each edge.
    inner = (tw * PAD / (1 + 2 * PAD), th * PAD / (1 + 2 * PAD),
             tw * (1 + PAD) / (1 + 2 * PAD), th * (1 + PAD) / (1 + 2 * PAD))
    inner_mask = np.zeros((th, tw), bool)
    inner_mask[round(inner[1]):round(inner[3]), round(inner[0]):round(inner[2])] = True

    acc_all, cnt_all = np.zeros((th, tw, 3)), np.zeros((th, tw))
    acc_pre, cnt_pre = np.zeros((th, tw, 3)), np.zeros((th, tw))
    best_cov, best_view = 0.0, (np.zeros((th, tw, 3)), np.zeros((th, tw)))
    first_blur = None
    contributing = 0
    video = []
    for t, (frame, a, d) in enumerate(zip(frames, ann, dets)):
        H, W = frame.shape[:2]
        out, blurred = egoblur_blur(frame, [b[:4] for b in d if b[4] > threshold])
        target = next((f for f in a["faces"] if f["target"]), None)
        cov = 0.0
        if target is not None:
            face_visible = geo.visible_mask_frame(target["box"], a["occluders"], W, H)
            if first_blur is None and face_visible.any() and (face_visible & ~blurred).sum() <= 0.5 * face_visible.sum():
                first_blur = t
            usable = geo.visible_mask_frame(padded(target["box"]), a["occluders"], W, H) & ~blurred
            M = to_template(target["box"], tw)
            px = cv2.warpAffine(out, M, (tw, th), flags=cv2.INTER_LINEAR).astype(np.float64)
            m = cv2.warpAffine(usable.astype(np.float32), M, (tw, th), flags=cv2.INTER_LINEAR) > 0.999
            cov = (m & inner_mask).sum() / inner_mask.sum()
            if cov > 0:
                contributing += 1
                acc_all[m] += px[m]
                cnt_all[m] += 1
                if first_blur is None:
                    acc_pre[m] += px[m]
                    cnt_pre[m] += 1
                if cov > best_cov:
                    best_cov = cov
                    one = np.zeros((th, tw, 3))
                    one[m] = px[m]
                    best_view = (one, m.astype(float))

        # Build-up video: EgoBlur's output next to the reconstruction so far.
        recon = cv2.resize(show(acc_all, cnt_all), (round(tw * H / th), H), interpolation=cv2.INTER_NEAREST)
        bar = np.full((40, W + recon.shape[1], 3), 24, np.uint8)
        so_far = ((cnt_all > 0) & inner_mask).sum() / inner_mask.sum()
        cv2.putText(bar, f"{name} frame {t + 1}/{len(frames)}   this frame leaks {cov:.0%} of the face   "
                         f"recovered so far {so_far:.0%}", (8, 26), FONT, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
        video.append(np.vstack([np.hstack([out, recon]), bar]))

    def coverage(cnt):
        return float(((cnt > 0) & inner_mask).sum() / inner_mask.sum())

    recovered = (cnt_all > 0) & inner_mask
    mean = show(acc_all, cnt_all).astype(np.float64)
    mse = ((mean[recovered] - ref[recovered].astype(np.float64)) ** 2).mean() if recovered.any() else float("nan")
    stats = {
        "clip": name,
        "frames_contributing": contributing,
        "first_blurred_frame": first_blur,
        "best_single_frame": round(best_cov, 4),
        "all_frames": round(coverage(cnt_all), 4),
        "before_first_blur": round(coverage(cnt_pre), 4),
        "psnr_recovered_db": round(10 * np.log10(255**2 / mse), 2) if mse == mse and mse > 0 else None,
    }
    first = "never" if first_blur is None else f"frame {first_blur + 1}"
    tile = np.hstack([
        panel(ref, "original face", "(not available to attacker)", inner),
        panel(show(*best_view), "best single EgoBlur frame", f"{best_cov:.0%} of face leaked", inner),
        panel(show(acc_all, cnt_all), f"stitched from {contributing} frames", f"{stats['all_frames']:.0%} of face recovered", inner),
        panel(show(acc_pre, cnt_pre), f"before first blur ({first})", f"{stats['before_first_blur']:.0%} of face recovered", inner),
    ])
    label = np.full((28, tile.shape[1], 3), 40, np.uint8)
    cv2.putText(label, name, (6, 20), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([label, tile]), video, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/faces-v0"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--make-refs", action="store_true")
    ap.add_argument("--clips", nargs="*", help="clip names to run (default: all)")
    args = ap.parse_args()
    if args.make_refs:
        make_refs(args.data, args.raw)
        return

    manifest = json.loads((args.data / "manifest.json").read_text())
    out_dir = args.data / "attack"
    (out_dir / "video").mkdir(parents=True, exist_ok=True)
    tiles, all_stats, reel = {}, [], []
    start = time.time()
    for clip in manifest["videos"]:
        name = Path(clip["file"]).stem
        if args.clips and name not in args.clips:
            continue
        det = json.loads((args.data / "egoblur" / f"{name}.json").read_text())
        ann = json.loads((args.data / clip["annotations"]).read_text())["frames"]
        ref = cv2.imread(str(out_dir / "refs" / f"{name}.png"))
        tile, video, stats = attack_clip(
            name, read_frames(args.data / clip["file"]), ann, det["frames"], det["default_threshold"], ref
        )
        tiles[name] = tile
        all_stats.append(stats)
        write_video(out_dir / "video" / f"attack_{name}.mp4", video, clip["fps"] / 2)
        reel.extend(video)
        print(f"{name}: {stats}  [{time.time() - start:.0f}s]", flush=True)

    for kind in sorted({n.split("_")[0] for n in tiles}):
        rows = [t for n, t in tiles.items() if n.split("_")[0] == kind]
        if rows:
            width = max(r.shape[1] for r in rows)
            rows = [np.pad(r, ((0, 8), (0, width - r.shape[1]), (0, 0))) for r in rows]
            cv2.imwrite(str(out_dir / f"sheet_{kind}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if reel:
        width = max(f.shape[1] for f in reel)
        width += width % 2
        reel = [np.pad(f, ((0, 0), (0, width - f.shape[1]), (0, 0))) for f in reel]
        write_video(out_dir / "video" / "attack_all_clips.mp4", reel, manifest["videos"][0]["fps"] / 2)
    (out_dir / "summary.json").write_text(json.dumps(all_stats, indent=1))
    print(f"done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
